import type { Metadata } from "next";
import "./studio.css";

export const metadata: Metadata = {
  title: "DramaRAG Studio",
  description: "Chinese-to-Thai subtitle translation, review, and comparative evaluation.",
  other: { "page-type": "software", "site-kind": "software" },
};

export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="th" data-type="software"><body>{children}</body></html>;
}
