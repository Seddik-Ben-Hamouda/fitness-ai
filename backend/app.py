"""Local web backend for live workouts, Supabase accounts, and XP."""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO

from scripts.mqtt_publisher import MqttRepPublisher
from scripts.pushup_counter import (
    PushupRepCounter,
    process_frame as process_pushup_frame,
)
from scripts.squat_counter import (
    SquatRepCounter,
    process_frame as process_squat_frame,
    resolve_device,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = PROJECT_ROOT / "web"
POSE_MODEL = PROJECT_ROOT / "yolo26m-pose.pt"
COOKIE_NAME = "fitness_session"
MINIMUM_KEYPOINT_CONFIDENCE = 0.35
SESSION_MAX_AGE = 7 * 24 * 60 * 60
PASSWORD_HASH_ITERATIONS = 600_000
logger = logging.getLogger(__name__)

load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="Fitness AI")
app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")
active_workout = asyncio.Lock()


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=24)
    password: str = Field(min_length=8, max_length=128)
    confirm_password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=24)
    password: str = Field(min_length=1, max_length=128)


def normalize_username(username: str) -> str:
    normalized = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{3,24}", normalized):
        raise HTTPException(
            status_code=422,
            detail="Username must be 3-24 characters using letters, numbers, or underscores.",
        )
    return normalized


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS
    )
    return "$".join(
        (
            "pbkdf2_sha256",
            str(PASSWORD_HASH_ITERATIONS),
            base64.urlsafe_b64encode(salt).decode("ascii"),
            base64.urlsafe_b64encode(password_hash).decode("ascii"),
        )
    )


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iterations, salt_text, hash_text = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256" or int(iterations) != PASSWORD_HASH_ITERATIONS:
            return False
        salt = base64.urlsafe_b64decode(salt_text)
        expected_hash = base64.urlsafe_b64decode(hash_text)
    except (ValueError, TypeError):
        return False

    actual_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS
    )
    return hmac.compare_digest(actual_hash, expected_hash)


def supabase_settings() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    missing = [
        name
        for name, value in (
            ("SUPABASE_URL", url),
            ("SUPABASE_SERVICE_ROLE_KEY", service_key),
        )
        if not value
    ]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Add {', '.join(missing)} to the project .env file.",
        )
    return url, service_key


async def supabase_request(
    method: str,
    path: str,
    *,
    payload: dict | None = None,
    params: dict | None = None,
    prefer: str | None = None,
):
    url, service_key = supabase_settings()
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
    }
    if prefer:
        headers["Prefer"] = prefer

    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            response = await client.request(
                method,
                f"{url}{path}",
                headers=headers,
                params=params,
                json=payload,
            )
    except httpx.RequestError as error:
        raise HTTPException(
            status_code=502,
            detail="Could not reach Supabase. Check the project URL and internet connection.",
        ) from error

    if response.is_error:
        try:
            error_body = response.json()
            if isinstance(error_body, dict):
                detail = (
                    error_body.get("msg")
                    or error_body.get("message")
                    or error_body.get("error_description")
                    or error_body.get("error")
                )
            else:
                detail = None
        except ValueError:
            detail = None
        logger.error(
            "Supabase request failed: %s %s returned HTTP %s: %s",
            method,
            path,
            response.status_code,
            detail or "No error details returned.",
        )
        raise HTTPException(
            status_code=response.status_code
            if response.status_code < 500
            else 502,
            detail="The account service is temporarily unavailable. Please try again later.",
        )
    if not response.content:
        return None
    return response.json()


async def get_account(user_id: str) -> dict:
    rows = await supabase_request(
        "GET",
        "/rest/v1/fitness_accounts",
        params={
            "select": "user_id,username,total_xp",
            "user_id": f"eq.{user_id}",
            "limit": "1",
        },
    )
    if not rows:
        raise HTTPException(
            status_code=401,
            detail="Please sign in again.",
        )
    return rows[0]


def public_account(account: dict) -> dict:
    return {
        "user_id": account["user_id"],
        "username": account["username"],
        "total_xp": account["total_xp"],
    }


def session_token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


async def create_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=SESSION_MAX_AGE)
    ).isoformat()
    await supabase_request(
        "POST",
        "/rest/v1/fitness_sessions",
        payload={
            "token_hash": session_token_hash(token),
            "user_id": user_id,
            "expires_at": expires_at,
        },
        prefer="return=minimal",
    )
    return token


async def get_session_user(token: str) -> dict:
    sessions = await supabase_request(
        "GET",
        "/rest/v1/fitness_sessions",
        params={
            "select": "user_id",
            "token_hash": f"eq.{session_token_hash(token)}",
            "expires_at": f"gt.{datetime.now(timezone.utc).isoformat()}",
            "limit": "1",
        },
    )
    if not sessions:
        raise HTTPException(status_code=401, detail="Please sign in.")
    return await get_account(sessions[0]["user_id"])


async def require_user(request: Request) -> tuple[str, dict]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Please sign in.")
    return token, await get_session_user(token)


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
    )


async def revoke_session(token: str) -> None:
    await supabase_request(
        "DELETE",
        "/rest/v1/fitness_sessions",
        params={"token_hash": f"eq.{session_token_hash(token)}"},
        prefer="return=minimal",
    )


async def award_xp(user_id: str, repetitions: int) -> int:
    account = await get_account(user_id)
    new_total = int(account["total_xp"]) + repetitions
    if repetitions == 0:
        return int(account["total_xp"])

    updated = await supabase_request(
        "PATCH",
        "/rest/v1/fitness_accounts",
        params={"user_id": f"eq.{user_id}"},
        payload={"total_xp": new_total},
        prefer="return=representation",
    )
    if not updated:
        raise HTTPException(
            status_code=503,
            detail="Could not save XP. Check the fitness_accounts table permissions.",
        )
    return int(updated[0]["total_xp"])


class LiveWorkout:
    """Keep the model and repetition state for one browser workout session."""

    def __init__(self, exercise: str, mqtt_enabled: bool) -> None:
        if not POSE_MODEL.is_file():
            raise FileNotFoundError(f"YOLO pose model not found: {POSE_MODEL}")

        self.exercise = exercise
        self.device_name, _ = resolve_device("auto")
        self.model = YOLO(str(POSE_MODEL))
        self.angle_history: deque[float] = deque(maxlen=5)
        if exercise == "squat":
            self.counter = SquatRepCounter(110.0, 155.0)
            self.publisher_exercise = "squat"
        else:
            self.counter = PushupRepCounter(100.0, 155.0)
            self.publisher_exercise = "push-up"
        self.publisher = (
            MqttRepPublisher(self.publisher_exercise) if mqtt_enabled else None
        )

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, str, int, bool]:
        if self.exercise == "squat":
            output, status, valid_angle = process_squat_frame(
                frame,
                self.model,
                self.device_name,
                self.counter,
                self.angle_history,
                MINIMUM_KEYPOINT_CONFIDENCE,
                self.publisher,
            )
        else:
            output, status, valid_angle = process_pushup_frame(
                frame,
                self.model,
                self.device_name,
                self.counter,
                self.angle_history,
                MINIMUM_KEYPOINT_CONFIDENCE,
                self.publisher,
            )
        return output, status, self.counter.repetitions, valid_angle

    def close(self) -> None:
        if self.publisher is not None:
            self.publisher.close()


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/auth/register")
async def register(payload: RegisterRequest, response: Response) -> dict:
    if payload.password != payload.confirm_password:
        raise HTTPException(status_code=422, detail="Passwords do not match.")
    username = normalize_username(payload.username)
    password_hash = await run_in_threadpool(hash_password, payload.password)
    try:
        accounts = await supabase_request(
            "POST",
            "/rest/v1/fitness_accounts",
            payload={"username": username, "password_hash": password_hash},
            prefer="return=representation",
        )
    except HTTPException as error:
        if error.status_code == 409:
            raise HTTPException(
                status_code=409, detail="That username is already taken."
            ) from error
        raise
    if not accounts:
        raise HTTPException(
            status_code=503,
            detail="Could not create account. Run backend/supabase_schema.sql in Supabase.",
        )

    account = accounts[0]
    token = await create_session(account["user_id"])
    set_session_cookie(response, token)
    return {"profile": public_account(account)}


@app.post("/api/auth/login")
async def login(payload: LoginRequest, response: Response) -> dict:
    username = normalize_username(payload.username)
    accounts = await supabase_request(
        "GET",
        "/rest/v1/fitness_accounts",
        params={
            "select": "user_id,username,password_hash,total_xp",
            "username": f"eq.{username}",
            "limit": "1",
        },
    )
    if not accounts or not await run_in_threadpool(
        verify_password, payload.password, accounts[0]["password_hash"]
    ):
        raise HTTPException(status_code=401, detail="Incorrect username or password.")

    account = accounts[0]
    token = await create_session(account["user_id"])
    set_session_cookie(response, token)
    return {"profile": public_account(account)}


@app.post("/api/auth/logout")
async def logout(request: Request, response: Response) -> dict[str, str]:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        await revoke_session(token)
    response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="lax")
    return {"status": "signed out"}


@app.get("/api/session")
async def session(request: Request) -> dict:
    _, account = await require_user(request)
    return {"profile": public_account(account)}


@app.get("/api/leaderboard")
async def leaderboard(request: Request) -> list[dict]:
    await require_user(request)
    return await supabase_request(
        "GET",
        "/rest/v1/fitness_accounts",
        params={
            "select": "user_id,username,total_xp",
            "order": "total_xp.desc,username.asc",
            "limit": "10",
        },
    )


@app.websocket("/ws/workout/{exercise}")
async def workout_socket(websocket: WebSocket, exercise: str) -> None:
    await websocket.accept()
    if exercise not in {"squat", "push-up"}:
        await websocket.send_json({"type": "error", "message": "Unknown exercise."})
        await websocket.close(code=1008)
        return

    token = websocket.cookies.get(COOKIE_NAME)
    if not token:
        await websocket.send_json({"type": "error", "message": "Please sign in again."})
        await websocket.close(code=1008)
        return
    try:
        user = await get_session_user(token)
    except HTTPException as error:
        message = (
            "Your session expired. Sign in again."
            if error.status_code == 401
            else error.detail
        )
        await websocket.send_json({"type": "error", "message": message})
        await websocket.close(code=1008)
        return

    if active_workout.locked():
        await websocket.send_json(
            {"type": "error", "message": "Another workout is already active."}
        )
        await websocket.close(code=1008)
        return

    await active_workout.acquire()
    workout = None
    try:
        mqtt_enabled = websocket.query_params.get("mqtt", "1") == "1"
        try:
            await get_account(user["user_id"])
            workout = await run_in_threadpool(LiveWorkout, exercise, mqtt_enabled)
        except (
            ConnectionError,
            FileNotFoundError,
            HTTPException,
            RuntimeError,
            TimeoutError,
            ValueError,
        ) as error:
            message = error.detail if isinstance(error, HTTPException) else str(error)
            await websocket.send_json({"type": "error", "message": message})
            await websocket.close(code=1011)
            return

        await websocket.send_json(
            {"type": "ready", "exercise": exercise, "device": workout.device_name}
        )
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            command_text = message.get("text")
            if command_text is not None:
                try:
                    command = json.loads(command_text)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {"type": "error", "message": "Invalid workout command."}
                    )
                    continue
                if not isinstance(command, dict) or command.get("type") != "finish":
                    await websocket.send_json(
                        {"type": "error", "message": "Unknown workout command."}
                    )
                    continue
                try:
                    total_xp = await award_xp(
                        user["user_id"], workout.counter.repetitions
                    )
                except HTTPException as error:
                    await websocket.send_json(
                        {"type": "error", "message": error.detail}
                    )
                    await websocket.close(code=1011)
                    return
                await websocket.send_json(
                    {
                        "type": "finished",
                        "repetitions": workout.counter.repetitions,
                        "xp_awarded": workout.counter.repetitions,
                        "total_xp": total_xp,
                    }
                )
                await websocket.close()
                return

            encoded_frame = message.get("bytes")
            if encoded_frame is None:
                await websocket.send_json(
                    {"type": "error", "message": "Expected a camera frame."}
                )
                continue
            frame = cv2.imdecode(
                np.frombuffer(encoded_frame, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                await websocket.send_json(
                    {"type": "error", "message": "Could not decode a camera frame."}
                )
                continue

            try:
                output, status, repetitions, valid_angle = await run_in_threadpool(
                    workout.process, frame
                )
            except (ConnectionError, RuntimeError, ValueError) as error:
                await websocket.send_json({"type": "error", "message": str(error)})
                await websocket.close(code=1011)
                return
            encoded_output, jpeg = cv2.imencode(
                ".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 75]
            )
            if not encoded_output:
                raise RuntimeError("Could not encode the processed camera frame.")
            await websocket.send_bytes(jpeg.tobytes())
            await websocket.send_json(
                {
                    "type": "frame",
                    "repetitions": repetitions,
                    "session_xp": repetitions,
                    "status": status,
                    "valid_angle": valid_angle,
                }
            )
    except WebSocketDisconnect:
        pass
    finally:
        try:
            if workout is not None:
                await run_in_threadpool(workout.close)
        finally:
            active_workout.release()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
