/* ═══════════════════════════════════════════════════════════════════════════
   MedRisk AI Dashboard — app.js
   Shared utilities available on every page.
   ═══════════════════════════════════════════════════════════════════════════ */

/* ── Sidebar toggle ──────────────────────────────────────────────────────── */
const sidebar      = document.getElementById("sidebar");
const mainWrapper  = document.getElementById("main-wrapper");
const toggleBtn    = document.getElementById("sidebarToggle");

if (toggleBtn) {
  toggleBtn.addEventListener("click", () => {
    const isMobile = window.innerWidth < 769;
    if (isMobile) {
      sidebar.classList.toggle("open");
    } else {
      sidebar.classList.toggle("collapsed");
      mainWrapper.classList.toggle("full-width");
    }
  });

  // Close sidebar on mobile when clicking outside
  document.addEventListener("click", (e) => {
    if (window.innerWidth < 769 &&
        sidebar.classList.contains("open") &&
        !sidebar.contains(e.target) &&
        !toggleBtn.contains(e.target)) {
      sidebar.classList.remove("open");
    }
  });
}

/* ── Live clock ──────────────────────────────────────────────────────────── */
const clockEl = document.getElementById("live-clock");
function updateClock() {
  if (!clockEl) return;
  const now = new Date();
  clockEl.textContent = now.toLocaleString("en-US", {
    weekday: "short", month: "short", day: "numeric",
    hour: "2-digit", minute: "2-digit",
  });
}
updateClock();
setInterval(updateClock, 30_000);

/* ── Toast notifications ─────────────────────────────────────────────────── */
function showToast(message, type = "success") {
  const toastEl = document.getElementById("app-toast");
  if (!toastEl) return;

  const colors = {
    success:   "#198754",
    danger:    "#dc3545",
    warning:   "#ffc107",
    secondary: "#6c757d",
    primary:   "#0d6efd",
  };
  toastEl.style.background = colors[type] || colors.success;
  document.getElementById("app-toast-body").textContent = message;

  const toast = bootstrap.Toast.getOrCreateInstance(toastEl, { delay: 3500 });
  toast.show();
}

/* ── Fetch JSON helper (wraps fetch with error handling) ─────────────────── */
async function fetchJSON(url, options = {}) {
  try {
    const res  = await fetch(url, options);
    const data = await res.json();
    return data;
  } catch (err) {
    console.error("fetchJSON error:", err);
    showToast("Network error — please try again.", "danger");
    return {};
  }
}

/* ── Update alert badges in sidebar + topbar ─────────────────────────────── */
function updateBadges(count) {
  const sidebarBadge = document.getElementById("sidebar-alert-badge");
  const topbarBadge  = document.getElementById("topbar-alert-badge");

  [sidebarBadge, topbarBadge].forEach(el => {
    if (!el) return;
    el.textContent = count;
    el.style.display = count > 0 ? "" : "none";
  });
}

/* ── Load alert count on every page ─────────────────────────────────────── */
(async function initBadges() {
  try {
    const alerts = await fetchJSON("/api/alerts");
    updateBadges(Array.isArray(alerts) ? alerts.length : 0);
  } catch (_) { /* silent */ }
})();
