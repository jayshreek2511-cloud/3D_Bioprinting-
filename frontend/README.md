# BioPrint quality-assessment frontend

React + TypeScript interface for the 3D bioprinting extrusion classifier.

## Run

```powershell
Set-Location frontend
$env:Path = 'C:\Program Files\nodejs;' + $env:Path
npm.cmd install
npm.cmd run dev
```

The app starts in demo mode when `VITE_API_URL` is unset. Copy `.env.example` to `.env` and set the URL to connect to the FastAPI endpoint.

## Build

```powershell
npm.cmd run build
```
