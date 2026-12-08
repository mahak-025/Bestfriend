// Local: same server serves the frontend, so API base is empty.
// Deployed: the frontend (Vercel) calls the backend (Render/Railway/Fly).
window.API_BASE =
  location.hostname === "localhost" || location.hostname === "127.0.0.1"
    ? ""
    : "https://your-backend-url.onrender.com";  // Replace with your deployed backend URL