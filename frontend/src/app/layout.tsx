import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Talent Market Scout | Joveo AI Enablement",
  description:
    "Human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen bg-slate-50 text-slate-900">
        {children}
      </body>
    </html>
  );
}
