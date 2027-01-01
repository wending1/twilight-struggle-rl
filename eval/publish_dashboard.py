"""One-shot static snapshot publisher for the Live RL Dashboard -> GitHub Pages (`gh-pages`).

Bundles `web/dashboard.html` + `checkpoints/leaderboard.json` + live `nvidia-smi` telemetry +
recent Markdown game traces into a single read-only, mobile-friendly `index.html` and pushes it
to an isolated `gh-pages` branch via the `gh` CLI (leaving `main` untouched, zero open ports).

Usage:
  python -m eval.publish_dashboard --repo wending1/twilight-struggle-rl
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.leaderboard import DEFAULT_STORE_PATH, REPO_ROOT, _recompute_global_elos_locked, load_leaderboard

WEB_DASHBOARD = REPO_ROOT / "web" / "dashboard.html"
REPLAY_DIR = REPO_ROOT / "replays"
DEFAULT_GH_CANDIDATES = (
    r"C:\Users\dwdob\.gemini\config\plugins\github\skills\github\scripts\gh.cmd",
    "gh",
)


def _find_gh() -> str:
    for c in DEFAULT_GH_CANDIDATES:
        if Path(c).exists():
            return c
        found = shutil.which(c)
        if found:
            return found
    raise FileNotFoundError("Could not locate `gh` CLI launcher.")


def _get_gpu_snapshot() -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": "CPU"}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            text=True,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        info["name"] = parts[0]
        info["util_pct"] = int(float(parts[1]))
        info["mem_used_gb"] = round(float(parts[2]) / 1024.0, 1)
        info["mem_total_gb"] = round(float(parts[3]) / 1024.0, 1)
        if len(parts) >= 6:
            info["power_w"] = round(float(parts[4]), 0)
            info["temp_c"] = int(float(parts[5]))
    except Exception:
        pass
    return info


def build_static_dashboard_html(max_replays: int = 6) -> str:
    """Embed live leaderboard JSON, GPU telemetry, and recent traces into a standalone static HTML."""
    raw_html = WEB_DASHBOARD.read_text(encoding="utf-8")
    lb = load_leaderboard(DEFAULT_STORE_PATH)
    # Re-solve full-graph Global BT Elo in memory so snapshot always reflects latest calibrated ratings
    if lb.get("match_ledger"):
        _recompute_global_elos_locked(lb, base_dir=REPO_ROOT)
    # Sync Elo trajectory history points to latest calibrated Global BT Elos (avoids stale pre-anchor spikes)
    elo_by_file = {
        (e.get("file") or Path(k).name): float(e["elo"])
        for k, e in (lb.get("checkpoints") or {}).items()
        if e.get("elo") is not None
    }
    if elo_by_file and lb.get("history"):
        lb = dict(lb)
        lb["history"] = [
            ({**h, "elo": elo_by_file[h["checkpoint"]]} if h.get("checkpoint") in elo_by_file else h)
            for h in lb["history"]
        ]
    # Trim rl_step_history to latest 250 steps so mobile loads stay fast & crisp
    if len(lb.get("rl_step_history", [])) > 250:
        lb = dict(lb)
        lb["rl_step_history"] = lb["rl_step_history"][-250:]
    gpu = _get_gpu_snapshot()

    replays_meta: List[Dict[str, Any]] = []
    replays_body: Dict[str, str] = {}
    if REPLAY_DIR.exists():
        files = sorted(REPLAY_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:max_replays]
        for f in files:
            txt = f.read_text(encoding="utf-8", errors="replace")
            if len(txt) > 90_000:
                txt = txt[:90_000] + "\n\n*(truncated for mobile snapshot)*"
            replays_meta.append(
                {"name": f.name, "size_kb": round(f.stat().st_size / 1024.0, 1), "mtime": f.stat().st_mtime}
            )
            replays_body[f.name] = txt

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()
    snapshot_payload = {
        "leaderboard": lb,
        "gpu": gpu,
        "replays": replays_meta,
        "replay_bodies": replays_body,
        "generated_at": now_str,
    }
    # Escape closing script tags inside JSON safely
    json_blob = json.dumps(snapshot_payload, ensure_ascii=False).replace("</", "<\\/")

    mobile_css = """
  /* Static Mobile Snapshot Overrides */
  .nav-actions, button.warn, #gen-trace-btn, #trace-us, #trace-ussr { display: none !important; }
  .snapshot-tag {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
    font-size: 11px; font-weight: 600; color: #bae6fd; background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.35);
  }
  @media (max-width: 720px) {
    header { padding: 11px 14px; }
    .container { padding: 12px 12px 26px; gap: 14px; }
    .card { padding: 13px 14px; }
    .stat-row { grid-template-columns: repeat(2, 1fr) !important; }
    .champ-name { font-size: 16px; }
    #replay-list { max-height: 180px !important; }
    .card > div[style*="grid-template-columns:260px 1fr"] { grid-template-columns: 1fr !important; }
  }
"""
    bootstrap_js = f"""<script>
window.__STATIC_SNAPSHOT__ = {json_blob};
(function() {{
  const snap = window.__STATIC_SNAPSHOT__;
  const origFetch = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = async function(url) {{
    const u = String(url || '');
    if (u.startsWith('/api/leaderboard')) {{
      return new Response(JSON.stringify({{ leaderboard: snap.leaderboard, gpu: snap.gpu }}), {{
        status: 200, headers: {{ 'Content-Type': 'application/json' }}
      }});
    }}
    if (u === '/api/replays') {{
      return new Response(JSON.stringify({{ replays: snap.replays }}), {{
        status: 200, headers: {{ 'Content-Type': 'application/json' }}
      }});
    }}
    if (u.startsWith('/api/replays/')) {{
      const name = decodeURIComponent(u.slice('/api/replays/'.length));
      const md = (snap.replay_bodies || {{}})[name];
      if (md !== undefined) {{
        return new Response(JSON.stringify({{ name, markdown: md }}), {{
          status: 200, headers: {{ 'Content-Type': 'application/json' }}
        }});
      }}
      return new Response('Not embedded in snapshot', {{ status: 404 }});
    }}
    return origFetch ? origFetch.apply(window, arguments) : new Response('Offline snapshot', {{ status: 503 }});
  }};
  const origSetInterval = window.setInterval;
  window.setInterval = function() {{ return 0; }};
  window.addEventListener('DOMContentLoaded', () => {{
    const brand = document.querySelector('.brand');
    if (brand) {{
      const badge = document.createElement('span');
      badge.className = 'snapshot-tag';
      const g = snap.gpu || {{}};
      const gExtra = (g.power_w && g.temp_c) ? ` · ${{g.power_w}}W · ${{g.temp_c}}°C` : '';
      badge.textContent = `📸 Snapshot ${{snap.generated_at}}${{gExtra}}`;
      brand.appendChild(badge);
    }}
    document.querySelectorAll('span').forEach(sp => {{
      if (sp.textContent && sp.textContent.trim() === 'Auto-refresh: 3s') {{
        sp.textContent = `Snapshot: ${{snap.generated_at}} (read-only)`;
      }}
    }});
  }});
}})();
</script>
<script>"""

    out_html = raw_html.replace("</style>", mobile_css + "</style>", 1)
    out_html = out_html.replace("<script>", bootstrap_js, 1)
    return out_html


def _gh_api(gh_bin: str, endpoint: str, method: str = "GET", json_body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cmd = [gh_bin, "api", endpoint]
    if method != "GET":
        cmd += ["-X", method]
    tmp_path: Optional[Path] = None
    try:
        if json_body is not None:
            fd, tmp_name = tempfile.mkstemp(prefix="gh_body_", suffix=".json")
            tmp_path = Path(tmp_name)
            with open(fd, "w", encoding="utf-8") as f:
                json.dump(json_body, f)
            cmd += ["--input", str(tmp_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gh api {method} {endpoint} failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
        return json.loads(res.stdout) if res.stdout.strip() else {}
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def publish_to_github_pages(repo: str, branch: str = "gh-pages", max_replays: int = 6) -> str:
    """Build static dashboard HTML and push it atomically to `branch`, enabling GitHub Pages if needed."""
    gh_bin = _find_gh()
    html = build_static_dashboard_html(max_replays=max_replays)
    b64_html = base64.b64encode(html.encode("utf-8")).decode("ascii")
    ts_lbl = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Check if gh-pages branch exists
    branch_exists = True
    try:
        _gh_api(gh_bin, f"repos/{repo}/git/ref/heads/{branch}")
    except RuntimeError:
        branch_exists = False

    if not branch_exists:
        blob_html = _gh_api(gh_bin, f"repos/{repo}/git/blobs", method="POST", json_body={"content": b64_html, "encoding": "base64"})
        blob_noj = _gh_api(gh_bin, f"repos/{repo}/git/blobs", method="POST", json_body={"content": "", "encoding": "utf-8"})
        tree = _gh_api(
            gh_bin,
            f"repos/{repo}/git/trees",
            method="POST",
            json_body={
                "tree": [
                    {"path": "index.html", "mode": "100644", "type": "blob", "sha": blob_html["sha"]},
                    {"path": ".nojekyll", "mode": "100644", "type": "blob", "sha": blob_noj["sha"]},
                ]
            },
        )
        commit = _gh_api(
            gh_bin,
            f"repos/{repo}/git/commits",
            method="POST",
            json_body={"message": f"Publish live RL dashboard snapshot ({ts_lbl})", "tree": tree["sha"], "parents": []},
        )
        _gh_api(
            gh_bin,
            f"repos/{repo}/git/refs",
            method="POST",
            json_body={"ref": f"refs/heads/{branch}", "sha": commit["sha"]},
        )
    else:
        existing_sha = None
        try:
            existing = _gh_api(gh_bin, f"repos/{repo}/contents/index.html?ref={branch}")
            existing_sha = existing.get("sha")
        except RuntimeError:
            existing_sha = None
        body: Dict[str, Any] = {
            "message": f"Update RL dashboard snapshot ({ts_lbl})",
            "content": b64_html,
            "branch": branch,
        }
        if existing_sha:
            body["sha"] = existing_sha
        _gh_api(gh_bin, f"repos/{repo}/contents/index.html", method="PUT", json_body=body)

    # Ensure GitHub Pages is enabled on `branch`
    pages_url = ""
    try:
        pg = _gh_api(gh_bin, f"repos/{repo}/pages")
        pages_url = pg.get("html_url", "")
    except RuntimeError:
        try:
            pg = _gh_api(
                gh_bin,
                f"repos/{repo}/pages",
                method="POST",
                json_body={"source": {"branch": branch, "path": "/"}},
            )
            pages_url = pg.get("html_url", "")
        except RuntimeError as exc:
            # Creating `gh-pages` auto-enables GitHub Pages asynchronously, causing a brief 404 -> 409 race.
            if "409" in str(exc) or "already enabled" in str(exc).lower():
                try:
                    pg = _gh_api(gh_bin, f"repos/{repo}/pages")
                    pages_url = pg.get("html_url", "")
                except RuntimeError:
                    pages_url = ""
            else:
                raise

    if not pages_url:
        owner, name = repo.split("/", 1)
        pages_url = f"https://{owner}.github.io/{name}/"
    print(f"Published static snapshot ({len(html)/1024:.1f} KB) to {repo}@{branch} -> {pages_url}")
    return pages_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish static RL dashboard snapshot to GitHub Pages")
    parser.add_argument("--repo", type=str, default="wending1/twilight-struggle-rl")
    parser.add_argument("--branch", type=str, default="gh-pages")
    parser.add_argument("--max-replays", type=int, default=6)
    args = parser.parse_args()
    publish_to_github_pages(repo=args.repo, branch=args.branch, max_replays=args.max_replays)


if __name__ == "__main__":
    main()
