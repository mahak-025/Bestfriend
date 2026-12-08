// Local: same server serves the frontend, so API base is empty.
// Deployed: the frontend (Vercel) calls the backend (Render).
window.API_BASE =
  location.hostname === "localhost" || location.hostname === "127.0.0.1"
    ? ""
    : "https://bestfriend-api-5zsi.onrender.com";