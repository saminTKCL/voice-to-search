const DEFAULT_API_BASE = "https://127.0.0.1:8444";

export function apiBaseUrl(): string {
  return (process.env.API_BASE_URL || DEFAULT_API_BASE).replace(/\/$/, "");
}

function insecureTls(): boolean {
  const flag = (process.env.API_TLS_INSECURE || "").trim().toLowerCase();
  return flag === "1" || flag === "true" || flag === "yes";
}

/** Server-side fetch to FastAPI (optionally ignore self-signed TLS). */
export async function backendFetch(
  path: string,
  init: RequestInit = {},
): Promise<Response> {
  const url = `${apiBaseUrl()}${path.startsWith("/") ? path : `/${path}`}`;
  const headers = new Headers(init.headers || {});
  if (!headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }

  // Local/LAN Fitting Room uses a self-signed cert; proxy only.
  const prev = process.env.NODE_TLS_REJECT_UNAUTHORIZED;
  if (insecureTls() && url.startsWith("https:")) {
    process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
  }
  try {
    return await fetch(url, { ...init, headers, cache: "no-store" });
  } finally {
    if (prev === undefined) {
      delete process.env.NODE_TLS_REJECT_UNAUTHORIZED;
    } else {
      process.env.NODE_TLS_REJECT_UNAUTHORIZED = prev;
    }
  }
}
