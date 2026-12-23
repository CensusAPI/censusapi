import { Route, Routes } from "react-router";
import { SiteHeader } from "@/components/site-header";
import { SiteFooter } from "@/components/site-footer";
import HomePage from "@/pages/home";
import DataPage from "@/pages/data";
import ApiPage from "@/pages/api";
import EconomicsPage from "@/pages/economics";
import PaperPage from "@/pages/paper";
import AccountPage from "@/pages/account";
import SearchPage from "@/pages/search";
import NotFoundPage from "@/pages/not-found";

/**
 * Static SPA served from site/dist by the Cloudflare Worker's assets binding
 * (wrangler.jsonc, `not_found_handling: "single-page-application"`). Paths the
 * Worker itself owns — `/healthz` and everything under `/v1/` — never reach this
 * router, and real files under site/public (like /papers/*.pdf) are served as
 * static assets before either. Note that `/account` is a CLIENT route: the page below calls the
 * Worker's `/v1/*` endpoints, but the page itself is a static asset.
 */
export default function App() {
  return (
    <div className="flex min-h-svh flex-col">
      <SiteHeader />
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/search" element={<SearchPage />} />
          <Route path="/data" element={<DataPage />} />
          <Route path="/api" element={<ApiPage />} />
          <Route path="/economics" element={<EconomicsPage />} />
          <Route path="/paper" element={<PaperPage />} />
          <Route path="/account" element={<AccountPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </main>
      <SiteFooter />
    </div>
  );
}
