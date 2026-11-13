import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Static HTML/JS → served by FastAPI on :8444 (same public URL as before).
  output: "export",
  images: { unoptimized: true },
  // Allow LAN/public IP access in `next dev`.
  allowedDevOrigins: [
    "160.25.184.100",
    "192.168.1.219",
    "localhost",
    "127.0.0.1",
  ],
};

export default nextConfig;
