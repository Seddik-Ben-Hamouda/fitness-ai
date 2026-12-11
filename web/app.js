const authPanel = document.querySelector("#auth-panel");
const appPanel = document.querySelector("#app-panel");
const authForm = document.querySelector("#auth-form");
const authTitle = document.querySelector("#auth-title");
const authModeToggle = document.querySelector("#auth-mode-toggle");
const authSubmit = document.querySelector("#auth-submit");
const authStatus = document.querySelector("#auth-status");
const confirmPasswordRow = document.querySelector("#confirm-password-row");
const confirmPasswordInput = document.querySelector("#confirm-password");
const usernameInput = document.querySelector("#username");
const passwordInput = document.querySelector("#password");
const accountName = document.querySelector("#account-name");
const totalXp = document.querySelector("#total-xp");
const logoutButton = document.querySelector("#logout-button");
const leaderboardList = document.querySelector("#leaderboard-list");
const exerciseButtons = document.querySelectorAll(".exercise-option");
const startButton = document.querySelector("#start-button");
const stopButton = document.querySelector("#stop-button");
const mqttToggle = document.querySelector("#mqtt-toggle");
const statusMessage = document.querySelector("#status");
const liveIndicator = document.querySelector("#live-indicator");
const activeExercise = document.querySelector("#active-exercise");
const repCount = document.querySelector("#rep-count");
const xpCount = document.querySelector("#xp-count");
const cameraSource = document.querySelector("#camera-source");
const frameCanvas = document.querySelector("#frame-canvas");
const processedFrame = document.querySelector("#processed-frame");
const cameraPlaceholder = document.querySelector("#camera-placeholder");

// ---- design-only UI refs (no backend involvement) ----
const landing = document.querySelector("#landing");
const authClose = document.querySelector("#auth-close");
const toast = document.querySelector("#toast");
const weekChart = document.querySelector("#week-chart");

let authMode = "login";
let currentUser = null;
let selectedExercise = "squat";
let cameraStream = null;
let socket = null;
let waitingForFrame = false;
let previousFrameUrl = null;
let workoutSaved = false;
let savedWorkoutMessage = "";
let latestEntries = [];

async function apiRequest(path, options = {}) {
  const headers = { ...options.headers };
  if (options.body) {
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(path, { ...options, headers });
  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    const error = new Error(data.detail || "The request failed.");
    error.status = response.status;
    throw error;
  }
  return data;
}

function setAuthStatus(message, isError = false) {
  authStatus.textContent = message;
  authStatus.classList.toggle("error", isError);
}

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

function setAuthMode(mode) {
  authMode = mode;
  const isRegister = mode === "register";
  authTitle.textContent = isRegister ? "Create your account" : "Sign in";
  authSubmit.textContent = isRegister ? "Create account" : "Sign in";
  authModeToggle.textContent = isRegister
    ? "Already registered? Sign in"
    : "Need an account? Register";
  confirmPasswordRow.hidden = !isRegister;
  confirmPasswordInput.required = isRegister;
  confirmPasswordInput.autocomplete = isRegister ? "new-password" : "off";
  passwordInput.autocomplete = isRegister ? "new-password" : "current-password";
  setAuthStatus("");
}

function showAuth(message = "") {
  currentUser = null;
  latestEntries = [];
  authPanel.hidden = true;
  appPanel.hidden = true;
  landing.hidden = false;
  document.body.classList.add("is-guest");
  document.body.classList.remove("is-user");
  setAuthStatus("");
  if (message) {
    showToast(message);
  }
}

function showApp(profile) {
  currentUser = profile;
  authPanel.hidden = true;
  landing.hidden = true;
  appPanel.hidden = false;
  document.body.classList.remove("is-guest");
  document.body.classList.add("is-user");
  accountName.textContent = profile.username;
  totalXp.textContent = profile.total_xp;
  setStatus("Choose an exercise and start when ready.");
  updateAccountUi();
  showView("home");
  void refreshLeaderboard();
}

function renderLeaderboard(entries) {
  leaderboardList.replaceChildren();
  if (!entries.length) {
    const empty = document.createElement("li");
    empty.className = "leaderboard-empty";
    empty.textContent = "No scores yet. Complete a workout to be first.";
    leaderboardList.append(empty);
    return;
  }

  entries.forEach((entry, index) => {
    const place = index + 1;
    const isYou = Boolean(currentUser && entry.user_id === currentUser.user_id);

    const row = document.createElement("li");
    row.className = "leaderboard-row";
    if (isYou) {
      row.classList.add("current-user");
    }

    const lead = document.createElement("span");
    lead.className = "lb-lead";
    if (place <= 3) {
      lead.classList.add(`c${place}`);
      lead.innerHTML = '<svg aria-hidden="true"><use href="#i-crown"/></svg>';
    } else {
      lead.textContent = String(place);
    }

    const avatar = document.createElement("span");
    avatar.className = "lb-avatar";
    avatar.textContent = (entry.username || "?").charAt(0);

    const name = document.createElement("span");
    name.className = "leaderboard-name";
    name.textContent = isYou ? "You" : entry.username;

    const score = document.createElement("span");
    score.className = "leaderboard-score";
    score.textContent = `${formatNumber(entry.total_xp)} XP`;

    const badge = document.createElement("span");
    badge.className = "lb-badge";
    if (place <= 3) {
      badge.classList.add(`b${place}`);
      badge.textContent = String(place);
    } else if (isYou) {
      badge.innerHTML = '<svg aria-hidden="true"><use href="#i-chev"/></svg>';
    }

    row.append(lead, avatar, name, score, badge);
    leaderboardList.append(row);
  });
}

async function refreshLeaderboard() {
  try {
    const entries = await apiRequest("/api/leaderboard");
    latestEntries = entries;
    renderLeaderboard(entries);
    updateAccountUi();
  } catch (error) {
    const row = document.createElement("li");
    row.className = "leaderboard-empty";
    row.textContent = error.message;
    leaderboardList.replaceChildren(row);
  }
}

async function loadExistingSession() {
  try {
    const result = await apiRequest("/api/session");
    showApp(result.profile);
  } catch (error) {
    if (error.status !== 401) {
      showToast(error.message);
    }
  } finally {
    document.body.classList.remove("booting");
  }
}

authModeToggle.addEventListener("click", () => {
  setAuthMode(authMode === "login" ? "register" : "login");
});

authForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  authSubmit.disabled = true;
  setAuthStatus(authMode === "register" ? "Creating account…" : "Signing in…");

  const payload = {
    username: usernameInput.value.trim(),
    password: passwordInput.value,
  };
  let path = "/api/auth/login";
  if (authMode === "register") {
    path = "/api/auth/register";
    payload.confirm_password = confirmPasswordInput.value;
  }

  try {
    const result = await apiRequest(path, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    showApp(result.profile);
    authForm.reset();
  } catch (error) {
    setAuthStatus(error.message, true);
  } finally {
    authSubmit.disabled = false;
  }
});

logoutButton.addEventListener("click", async () => {
  if (socket && socket.readyState === WebSocket.OPEN) {
    setStatus("Finish the workout before signing out.", true);
    return;
  }
  try {
    await apiRequest("/api/auth/logout", { method: "POST" });
    showAuth("You have signed out.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

function setExercise(exercise) {
  selectedExercise = exercise;
  activeExercise.textContent = exercise === "squat" ? "Squat session" : "Push-up session";
  exerciseButtons.forEach((button) => {
    const isSelected = button.dataset.exercise === exercise;
    button.classList.toggle("selected", isSelected);
    button.setAttribute("aria-pressed", String(isSelected));
  });
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  cameraSource.srcObject = null;
}

function resetWorkoutUi() {
  startButton.disabled = false;
  stopButton.disabled = true;
  exerciseButtons.forEach((button) => {
    button.disabled = false;
  });
  mqttToggle.disabled = false;
  liveIndicator.classList.remove("active");
  liveIndicator.innerHTML = '<span class="dot"></span> READY';
}

function sendFinishCommand() {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }
  stopButton.disabled = true;
  setStatus("Saving your XP…");
  socket.send(JSON.stringify({ type: "finish" }));
}

async function sendNextFrame() {
  if (
    !socket ||
    socket.readyState !== WebSocket.OPEN ||
    waitingForFrame ||
    cameraSource.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
  ) {
    return;
  }

  const width = Math.min(cameraSource.videoWidth, 640);
  const height = Math.round((cameraSource.videoHeight / cameraSource.videoWidth) * width);
  frameCanvas.width = width;
  frameCanvas.height = height;
  frameCanvas.getContext("2d").drawImage(cameraSource, 0, 0, width, height);

  const image = await new Promise((resolve) => {
    frameCanvas.toBlob(resolve, "image/jpeg", 0.72);
  });
  if (!image || !socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }
  waitingForFrame = true;
  socket.send(image);
}

async function startWorkout() {
  startButton.disabled = true;
  exerciseButtons.forEach((button) => {
    button.disabled = true;
  });
  mqttToggle.disabled = true;
  workoutSaved = false;
  savedWorkoutMessage = "";
  waitingForFrame = false;
  repCount.textContent = "0";
  xpCount.textContent = "0";
  processedFrame.hidden = true;
  cameraPlaceholder.hidden = false;
  if (previousFrameUrl) {
    URL.revokeObjectURL(previousFrameUrl);
    previousFrameUrl = null;
  }
  setStatus("Requesting camera access…");

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
    });
    cameraSource.srcObject = cameraStream;
    await cameraSource.play();

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const mqtt = mqttToggle.checked ? "1" : "0";
    const url = `${protocol}//${window.location.host}/ws/workout/${selectedExercise}?mqtt=${mqtt}`;
    socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";

    socket.onmessage = (event) => {
      if (typeof event.data !== "string") {
        const imageBlob = new Blob([event.data], { type: "image/jpeg" });
        if (previousFrameUrl) {
          URL.revokeObjectURL(previousFrameUrl);
        }
        previousFrameUrl = URL.createObjectURL(imageBlob);
        processedFrame.src = previousFrameUrl;
        processedFrame.hidden = false;
        cameraPlaceholder.hidden = true;
        return;
      }

      const message = JSON.parse(event.data);
      if (message.type === "ready") {
        liveIndicator.classList.add("active");
        liveIndicator.innerHTML = '<span class="dot"></span> LIVE';
        stopButton.disabled = false;
        const device = message.device === "cpu" ? "CPU" : `GPU ${message.device}`;
        setStatus(`Camera connected · ${device} inference`);
        void sendNextFrame();
      } else if (message.type === "frame") {
        repCount.textContent = message.repetitions;
        xpCount.textContent = message.session_xp;
        setStatus(message.status);
        waitingForFrame = false;
        window.setTimeout(() => void sendNextFrame(), 30);
      } else if (message.type === "finished") {
        workoutSaved = true;
        totalXp.textContent = message.total_xp;
        if (currentUser) {
          currentUser.total_xp = message.total_xp;
        }
        recordWorkout(message.xp_awarded, Number(repCount.textContent) || 0);
        updateAccountUi();
        savedWorkoutMessage = `Workout saved · +${message.xp_awarded} XP`;
        setStatus(savedWorkoutMessage);
        void refreshLeaderboard();
        if (socket) {
          socket.close();
        }
      } else if (message.type === "error") {
        setStatus(message.message, true);
        if (socket) {
          socket.close();
        }
      }
    };

    socket.onerror = () => {
      setStatus("The workout connection failed. Check that the local app is running.", true);
    };
    socket.onclose = () => {
      const hasError = statusMessage.classList.contains("error");
      socket = null;
      stopCamera();
      resetWorkoutUi();
      if (workoutSaved) {
        setStatus(savedWorkoutMessage);
      } else if (!hasError) {
        setStatus("Workout stopped. Finish to save XP.");
      }
    };
  } catch (error) {
    stopCamera();
    resetWorkoutUi();
    setStatus(error.message || "Could not start the camera.", true);
  }
}

exerciseButtons.forEach((button) => {
  button.addEventListener("click", () => setExercise(button.dataset.exercise));
});

startButton.addEventListener("click", () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Camera access requires opening this app at localhost.", true);
    return;
  }
  void startWorkout();
});

stopButton.addEventListener("click", sendFinishCommand);

/* =========================================================
   Design layer: navigation, dialog, rank tiers, weekly chart.
   Purely presentational — nothing below talks to the backend.
   ========================================================= */
const TIERS = [
  { name: "Bronze", min: 0, c1: "#f0a468", c2: "#8d4a1c" },
  { name: "Silver", min: 500, c1: "#f1f2f5", c2: "#8a909b" },
  { name: "Gold", min: 2000, c1: "#ffd24a", c2: "#d98a00" },
  { name: "Platinum", min: 5000, c1: "#aef0fb", c2: "#4aa1bd" },
  { name: "Diamond", min: 10000, c1: "#c6b5ff", c2: "#5f43dc" },
];

function formatNumber(value) {
  return Number(value || 0).toLocaleString("en-US");
}

function formatShort(value) {
  const n = Number(value || 0);
  if (n >= 10000) return `${(n / 1000).toFixed(n >= 100000 ? 0 : 1).replace(/\.0$/, "")}K`;
  return formatNumber(n);
}

function tierFor(xp) {
  let index = 0;
  TIERS.forEach((tier, i) => {
    if (xp >= tier.min) index = i;
  });
  return { index, tier: TIERS[index], next: TIERS[index + 1] || null };
}

let toastTimer = null;
function showToast(message) {
  toast.textContent = message;
  toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toast.hidden = true;
  }, 3500);
}

/* ---- local weekly progress (stored in this browser only) ---- */
function progressKey() {
  return `gym:progress:${currentUser ? currentUser.user_id : "guest"}`;
}

function dayKey(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function loadProgress() {
  try {
    return JSON.parse(window.localStorage.getItem(progressKey()) || "{}") || {};
  } catch {
    return {};
  }
}

function recordWorkout(xp, reps) {
  if (!currentUser) return;
  try {
    const data = loadProgress();
    const key = dayKey(new Date());
    const day = data[key] || { xp: 0, reps: 0 };
    day.xp += Number(xp) || 0;
    day.reps += Number(reps) || 0;
    data[key] = day;
    window.localStorage.setItem(progressKey(), JSON.stringify(data));
  } catch {
    /* storage unavailable: the chart just stays empty */
  }
}

function currentWeekDays() {
  const today = new Date();
  const monday = new Date(today.getFullYear(), today.getMonth(), today.getDate());
  monday.setDate(monday.getDate() - ((monday.getDay() + 6) % 7));
  return Array.from({ length: 7 }, (_, i) => {
    const d = new Date(monday);
    d.setDate(monday.getDate() + i);
    return dayKey(d);
  });
}

function drawWeekChart(values) {
  const W = 320;
  const H = 130;
  const padX = 22;
  const top = 26;
  const bottom = 14;
  const max = Math.max(...values, 1);
  const pts = values.map((v, i) => [
    padX + (i * (W - padX * 2)) / (values.length - 1),
    H - bottom - (v / max) * (H - top - bottom),
  ]);

  let line = `M${pts[0][0]},${pts[0][1]}`;
  for (let i = 1; i < pts.length; i += 1) {
    const midX = (pts[i - 1][0] + pts[i][0]) / 2;
    line += ` C${midX},${pts[i - 1][1]} ${midX},${pts[i][1]} ${pts[i][0]},${pts[i][1]}`;
  }
  const area = `${line} L${pts[pts.length - 1][0]},${H} L${pts[0][0]},${H} Z`;

  const grid = pts
    .map(([x]) => `<line x1="${x}" y1="8" x2="${x}" y2="${H}" stroke="rgba(255,255,255,.07)"/>`)
    .join("");
  const dots = pts
    .map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.4" fill="#ff6a00"/>`)
    .join("");

  weekChart.innerHTML = `
    <defs>
      <linearGradient id="chart-fill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#ff6a00" stop-opacity=".4"/>
        <stop offset="1" stop-color="#ff6a00" stop-opacity="0"/>
      </linearGradient>
    </defs>
    ${grid}
    <path d="${area}" fill="url(#chart-fill)"/>
    <path d="${line}" fill="none" stroke="#ff6a00" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    ${dots}`;
}

/* ---- refresh every number that depends on the account ---- */
function updateAccountUi() {
  if (!currentUser) return;
  const xp = Number(currentUser.total_xp) || 0;
  const { tier, next } = tierFor(xp);

  const placeIndex = latestEntries.findIndex((entry) => entry.user_id === currentUser.user_id);
  const place = placeIndex >= 0 ? placeIndex + 1 : null;

  const set = (selector, value) =>
    document.querySelectorAll(selector).forEach((el) => {
      el.textContent = value;
    });

  set("[data-user-name]", currentUser.username);
  set("[data-avatar-initial]", (currentUser.username || "A").charAt(0));
  set("[data-tier-name]", tier.name);
  set("[data-rank-num]", place ? `#${place}` : "#–");
  set("[data-rank-short]", place ? String(place) : "–");
  set("[data-xp-full]", formatNumber(xp));
  set("[data-xp-short]", formatShort(xp));
  totalXp.textContent = formatNumber(xp);

  document.querySelectorAll("[data-tier-card]").forEach((el) => {
    el.dataset.tier = tier.name;
  });
  const [stopA, stopB] = document.querySelectorAll("#g-gold stop");
  stopA.style.stopColor = tier.c1;
  stopB.style.stopColor = tier.c2;

  const bar = document.querySelector("[data-tier-bar]");
  const caption = document.querySelector(".bar-caption");
  if (next) {
    const pct = Math.min(100, Math.max(0, ((xp - tier.min) / (next.min - tier.min)) * 100));
    bar.style.width = `${pct}%`;
    caption.innerHTML = `<b>${formatNumber(next.min - xp)} XP</b> to reach ${next.name}`;
  } else {
    bar.style.width = "100%";
    caption.textContent = "Top tier reached. Keep it up!";
  }

  const data = loadProgress();
  const week = currentWeekDays().map((key) => (data[key] ? data[key].xp : 0));
  const weekTotal = week.reduce((a, b) => a + b, 0);
  const repsTotal = Object.values(data).reduce((sum, day) => sum + (day.reps || 0), 0);
  set("[data-week-xp]", `+${formatNumber(weekTotal)} XP`);
  set("[data-reps-total]", formatShort(repsTotal));
  drawWeekChart(week);
}

/* ---- views (tabs) ---- */
function showView(name) {
  document.querySelectorAll("[data-view-name]").forEach((view) => {
    view.hidden = view.dataset.viewName !== name;
  });
  document.querySelectorAll(".tab[data-view], .nav-link[data-view]").forEach((item) => {
    item.classList.toggle("active", item.dataset.view === name);
  });
  window.scrollTo({ top: 0 });
}

document.querySelectorAll("[data-view]").forEach((item) => {
  item.addEventListener("click", () => showView(item.dataset.view));
});

document.querySelectorAll("[data-goto-exercise]").forEach((card) => {
  card.addEventListener("click", () => {
    setExercise(card.dataset.gotoExercise);
    showView("programs");
  });
});

/* ---- auth dialog ---- */
function openAuth(mode) {
  setAuthMode(mode);
  authPanel.hidden = false;
  usernameInput.focus();
}

function closeAuth() {
  authPanel.hidden = true;
  setAuthStatus("");
}

document.querySelectorAll("[data-open-auth]").forEach((trigger) => {
  trigger.addEventListener("click", () => openAuth(trigger.dataset.openAuth));
});
document.querySelector("#join-now").addEventListener("click", () => openAuth("register"));
authClose.addEventListener("click", closeAuth);
authPanel.addEventListener("click", (event) => {
  if (event.target === authPanel) closeAuth();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !authPanel.hidden) closeAuth();
});

setAuthMode("login");
void loadExistingSession();
