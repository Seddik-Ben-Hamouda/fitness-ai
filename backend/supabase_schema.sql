create table if not exists public.fitness_accounts (
    user_id uuid primary key default gen_random_uuid(),
    username text not null unique
        check (username ~ '^[a-z0-9_]{3,24}$'),
    password_hash text not null,
    total_xp integer not null default 0 check (total_xp >= 0),
    created_at timestamptz not null default now()
);

create table if not exists public.fitness_sessions (
    token_hash text primary key
        check (token_hash ~ '^[a-f0-9]{64}$'),
    user_id uuid not null
        references public.fitness_accounts (user_id) on delete cascade,
    expires_at timestamptz not null,
    created_at timestamptz not null default now()
);

create index if not exists fitness_sessions_user_id_idx
    on public.fitness_sessions (user_id);

alter table public.fitness_accounts enable row level security;
alter table public.fitness_sessions enable row level security;

revoke all on public.fitness_accounts from public, anon, authenticated;
revoke all on public.fitness_sessions from public, anon, authenticated;

grant select, insert, update, delete on public.fitness_accounts to service_role;
grant select, insert, update, delete on public.fitness_sessions to service_role;
