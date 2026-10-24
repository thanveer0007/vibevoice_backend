# Emotion Meter Backend (Windows development)

This FastAPI service receives WAV files from Flutter, runs a pretrained speech-emotion model, uploads the original audio to a private Supabase Storage bucket, saves the inference metadata in PostgreSQL, and returns JSON to Flutter.

## 1. Supabase setup

1. Create a private Storage bucket named `emotion-recordings`.
2. In SQL Editor, run:

```sql
create table if not exists public.recordings (
    id uuid primary key,
    storage_path text not null unique,
    emotion text not null,
    confidence double precision not null,
    scores jsonb not null,
    duration_seconds double precision not null,
    created_at timestamptz not null default now()
);

alter table public.recordings enable row level security;
grant usage on schema public to service_role;
grant all on table public.recordings to service_role;
```

If you use the new `sb_secret_...` key, it maps to the elevated `service_role` access. Keep it private. Supabase Data API settings must expose the table for Data API access.

## 2. Configure the environment

Copy `.env.example` to `.env` and fill in the real `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, and `API_KEY`. For a legacy project key, use `SUPABASE_SERVICE_ROLE_KEY` instead of `SUPABASE_SECRET_KEY`.

## 3. Windows commands

Open PowerShell in this folder:

```powershell
py -V:3.11 --version
py -V:3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```

The first start downloads the model and may take several minutes. Leave the terminal open.

## 4. Test

Open `http://127.0.0.1:8000/health`, then `http://127.0.0.1:8000/docs`. Use `POST /analyze`, enter your development API key in `X-API-Key`, and upload a genuine WAV file between 1 and 60 seconds, no larger than 15 MB.

Check Supabase Storage and the `recordings` table for the results.

## 5. Flutter networking

On a physical phone on the same Wi-Fi, use the computer's LAN IPv4 address, for example `http://192.168.1.10:8000`. For an Android emulator, use `http://10.0.2.2:8000`. Replace the example address with the right one. A server on a laptop is not public internet hosting; deployment and HTTPS are needed for remote users.

## Important limitations

- Development API key authentication is not sufficient for a released mobile app because app secrets can be extracted. Add user authentication and per-user access controls before production.
- This backend implements Option B: analysis occurs before upload to permanent storage. If inference fails, that audio is not retained.
- The model is trained on CREMA-D English acted-speech data. Validate it for your language and use case; predictions are uncertain estimates, not ground truth.
- The endpoint accepts valid WAV data. Rename conversion is not enough if your recorder creates M4A/AAC; configure WAV output or add proper decoding.



## Related Repository

The Flutter mobile application for this project is available here:

[ VibeVoice Flutter App ](https://github.com/thanveer0007/vibevoice-flutter)
