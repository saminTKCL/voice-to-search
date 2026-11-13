import type { Metadata } from "next";
import { Fraunces, Source_Sans_3 } from "next/font/google";
import "./globals.css";

const display = Fraunces({
  subsets: ["latin"],
  variable: "--font-display-next",
  weight: ["500", "700"],
});

const body = Source_Sans_3({
  subsets: ["latin"],
  variable: "--font-body-next",
  weight: ["400", "600"],
});

export const metadata: Metadata = {
  title: "Fitting Room",
  description: "Speak. Listen. Matched products.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable}`}>
      <body
        style={
          {
            ["--font-display" as string]: "var(--font-display-next), Georgia, serif",
            ["--font-body" as string]:
              'var(--font-body-next), "Segoe UI", sans-serif',
          } as React.CSSProperties
        }
      >
        <div className="atmosphere" aria-hidden="true" />
        {children}
      </body>
    </html>
  );
}
