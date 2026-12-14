"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Briefcase,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Loader2,
  MapPin,
  PauseCircle,
  Play,
  RefreshCw,
  Settings2,
  Sparkles,
} from "lucide-react";

import {
  fetchHealth,
  getUserPreferences,
  resumeScoutRun,
  saveUserPreferences,
  startScoutRun,
} from "@/lib/api";
import type {
  ConfidenceLevel,
  HealthResponse,
  HiringOutlookRating,
  HiringRequest,
  RunStatusResponse,
  SearchPlan,
  WorkMode,
} from "@/lib/types";

function formatMoney(amount: number | null | undefined, currency: string): string {
  if (amount == null) return "N/A";
  const cur = currency.toUpperCase();
  if (cur === "INR") {
    return `INR ${Math.round(amount).toLocaleString("en-IN")} (${(amount / 100000).toFixed(1)} LPA)`;
  }
  const symMap: Record<string, string> = {
    USD: "$",
    GBP: "£",
    EUR: "€",
    CAD: "CA$",
    AUD: "A$",
    SGD: "S$",
  };
  const sym = symMap[cur] || `${cur} `;
  return `${sym}${Math.round(amount).toLocaleString("en-US")}`;
}

function confidenceBadgeStyle(conf: ConfidenceLevel): string {
  if (conf === "High") return "bg-emerald-50 text-emerald-700 border-emerald-200";
  if (conf === "Medium") return "bg-amber-50 text-amber-700 border-amber-200";
  return "bg-slate-100 text-slate-600 border-slate-300";
}

function outlookBadgeStyle(rating: HiringOutlookRating): string {
  if (rating === "Favourable") return "bg-emerald-100 text-emerald-800 border-emerald-300";
  if (rating === "Competitive") return "bg-amber-100 text-amber-800 border-amber-300";
  return "bg-rose-100 text-rose-800 border-rose-300";
}

export default function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [userId, setUserId] = useState("csm_demo");
  const [savedCurrency, setSavedCurrency] = useState("");
  const [showPrefs, setShowPrefs] = useState(false);

  // Intake form state
  const [role, setRole] = useState("");
  const [location, setLocation] = useState("");
  const [seniority, setSeniority] = useState("");
  const [workMode, setWorkMode] = useState<"" | WorkMode>("");
  const [currency, setCurrency] = useState("");
  const [notes, setNotes] = useState("");
  const [requirePlanApproval, setRequirePlanApproval] = useState(false);

  // Execution state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runState, setRunState] = useState<RunStatusResponse | null>(null);

  // HITL Pause #1: Clarification answers
  const [answers, setAnswers] = useState<Record<string, string>>({});

  // HITL Pause #2: Editable SearchPlan
  const [planTitlesText, setPlanTitlesText] = useState("");
  const [planLocation, setPlanLocation] = useState("");
  const [planCountry, setPlanCountry] = useState("us");
  const [planDays, setPlanDays] = useState(30);
  const [planTarget, setPlanTarget] = useState(40);

  // UI toggles
  const [showRunNotes, setShowRunNotes] = useState(true);
  const [copiedType, setCopiedType] = useState<"md" | "json" | null>(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    getUserPreferences(userId)
      .then((res) => {
        if (res.preferences?.currency) {
          setSavedCurrency(res.preferences.currency);
        }
      })
      .catch(() => undefined);
  }, [userId]);

  // Sync editable state whenever a new interrupt arrives
  useEffect(() => {
    const intr = runState?.interrupt_payload;
    if (!intr) return;
    if (intr.type === "clarification" && intr.questions) {
      const init: Record<string, string> = {};
      intr.questions.forEach((q) => {
        init[q] = "";
      });
      setAnswers(init);
    } else if (intr.type === "plan_approval" && intr.search_plan) {
      const p: SearchPlan = intr.search_plan;
      setPlanTitlesText(p.title_variants.join(", "));
      setPlanLocation(p.location);
      setPlanCountry(p.country_code);
      setPlanDays(p.date_days);
      setPlanTarget(p.target_postings);
    }
  }, [runState]);

  async function handleStartRun(e: React.FormEvent) {
    e.preventDefault();
    if (!role.trim() || !location.trim()) {
      setError("Please provide both a role and a location.");
      return;
    }
    setLoading(true);
    setError(null);
    setRunState(null);
    try {
      const req: HiringRequest = {
        role: role.trim(),
        location: location.trim(),
        seniority: seniority.trim() || null,
        work_mode: workMode || null,
        currency: currency.trim().toUpperCase() || null,
        notes: notes.trim() || null,
      };
      const res = await startScoutRun({
        request: req,
        user_id: userId,
        require_plan_approval: requirePlanApproval,
      });
      setRunState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start run.");
    } finally {
      setLoading(false);
    }
  }

  async function handleSubmitClarification(e: React.FormEvent) {
    e.preventDefault();
    if (!runState) return;
    setLoading(true);
    setError(null);
    try {
      const res = await resumeScoutRun(runState.thread_id, { answers });
      setRunState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resume run.");
    } finally {
      setLoading(false);
    }
  }

  async function handleApprovePlan(e: React.FormEvent) {
    e.preventDefault();
    if (!runState) return;
    setLoading(true);
    setError(null);
    try {
      const titleVariants = planTitlesText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await resumeScoutRun(runState.thread_id, {
        search_plan: {
          title_variants: titleVariants.length > 0 ? titleVariants : [role.trim()],
          location: planLocation.trim(),
          country_code: planCountry.trim().toLowerCase() || "us",
          date_days: Number(planDays) || 30,
          target_postings: Number(planTarget) || 40,
        },
      });
      setRunState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to approve plan.");
    } finally {
      setLoading(false);
    }
  }

  async function handleRejectPlan() {
    if (!runState) return;
    setLoading(true);
    setError(null);
    try {
      const res = await resumeScoutRun(runState.thread_id, { approved: false });
      setRunState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reject plan.");
    } finally {
      setLoading(false);
    }
  }

  async function handleSavePrefs() {
    try {
      const res = await saveUserPreferences(userId, {
        currency: savedCurrency.trim().toUpperCase() || undefined,
      });
      setSavedCurrency(res.preferences.currency || "");
      setShowPrefs(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save preferences.");
    }
  }

  function applyPreset(presetRole: string, presetLocation: string) {
    setRole(presetRole);
    setLocation(presetLocation);
    setSeniority("");
    setWorkMode("");
    setCurrency("");
    setNotes("");
    setRunState(null);
    setError(null);
  }

  function copyContent(type: "md" | "json") {
    if (!runState?.brief) return;
    const text =
      type === "md"
        ? runState.brief_markdown || ""
        : JSON.stringify(runState.brief, null, 2);
    navigator.clipboard.writeText(text);
    setCopiedType(type);
    setTimeout(() => setCopiedType(null), 1800);
  }

  function downloadFile(type: "md" | "json") {
    if (!runState?.brief) return;
    const content =
      type === "md"
        ? runState.brief_markdown || ""
        : JSON.stringify(runState.brief, null, 2);
    const blob = new Blob([content], {
      type: type === "md" ? "text/markdown" : "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `market-brief-${runState.brief.role.toLowerCase().replace(/\s+/g, "-")}.${type}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const brief = runState?.brief;
  const intr = runState?.interrupt_payload;

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Top Bar */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold text-slate-900">
                Talent Market Scout
              </h1>
              <p className="text-xs text-slate-500">
                LangGraph HITL Agent · Live Adzuna Intelligence · Gemini Tiered Synthesis
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {health && (
              <div className="hidden sm:flex items-center gap-2 text-xs">
                <span
                  className={`rounded-full border px-2.5 py-1 font-medium ${
                    health.gemini_configured
                      ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                      : "border-rose-200 bg-rose-50 text-rose-700"
                  }`}
                >
                  Gemini: {health.gemini_configured ? "Key Configured" : "Missing Key"}
                </span>
                <span
                  className={`rounded-full border px-2.5 py-1 font-medium ${
                    health.adzuna_configured
                      ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                      : "border-rose-200 bg-rose-50 text-rose-700"
                  }`}
                >
                  Adzuna: {health.adzuna_configured ? "Key Configured" : "Missing Key"}
                </span>
              </div>
            )}

            <button
              type="button"
              onClick={() => setShowPrefs((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Settings2 className="h-3.5 w-3.5" />
              Preferences {savedCurrency ? `(${savedCurrency})` : ""}
            </button>
          </div>
        </div>

        {showPrefs && (
          <div className="border-t border-slate-100 bg-slate-50 px-6 py-3">
            <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-3 text-xs">
              <span className="font-medium text-slate-700">
                LangGraph Store (Cross-Run Memory):
              </span>
              <input
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                placeholder="User ID"
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-slate-800"
              />
              <input
                value={savedCurrency}
                onChange={(e) => setSavedCurrency(e.target.value)}
                placeholder="Default Currency (e.g. INR, USD)"
                className="w-52 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-slate-800"
              />
              <button
                type="button"
                onClick={handleSavePrefs}
                className="rounded-md bg-indigo-600 px-3 py-1 font-medium text-white hover:bg-indigo-700"
              >
                Save to Store
              </button>
            </div>
          </div>
        )}
      </header>

      <main className="mx-auto grid max-w-6xl gap-6 px-6 py-8 lg:grid-cols-12">
        {/* Left Column: Intake Form */}
        <section className="lg:col-span-4 space-y-5">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                New Hiring Request
              </h2>
              <span className="text-[11px] font-medium text-indigo-600">
                Step 1 · Intake
              </span>
            </div>

            <div className="mb-4 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => applyPreset("Data Analyst", "Bangalore")}
                className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-medium text-emerald-700 hover:bg-emerald-100"
              >
                Clear: Data Analyst, Bangalore
              </button>
              <button
                type="button"
                onClick={() => applyPreset("Engineer", "Texas")}
                className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-700 hover:bg-amber-100"
              >
                Ambiguous: Engineer, Texas
              </button>
            </div>

            <form onSubmit={handleStartRun} className="space-y-3.5">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Role Title *
                </label>
                <div className="relative">
                  <Briefcase className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                  <input
                    value={role}
                    onChange={(e) => setRole(e.target.value)}
                    placeholder="e.g. Data Analyst or Engineer"
                    className="w-full rounded-lg border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-indigo-500 focus:outline-none"
                    required
                  />
                </div>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Location *
                </label>
                <div className="relative">
                  <MapPin className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                  <input
                    value={location}
                    onChange={(e) => setLocation(e.target.value)}
                    placeholder="e.g. Bangalore or Texas"
                    className="w-full rounded-lg border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-indigo-500 focus:outline-none"
                    required
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    Seniority
                  </label>
                  <input
                    value={seniority}
                    onChange={(e) => setSeniority(e.target.value)}
                    placeholder="e.g. Senior"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    Currency
                  </label>
                  <input
                    value={currency}
                    onChange={(e) => setCurrency(e.target.value)}
                    placeholder={savedCurrency || "Auto (INR/USD)"}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Work Mode
                </label>
                <select
                  value={workMode}
                  onChange={(e) => setWorkMode(e.target.value as "" | WorkMode)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                >
                  <option value="">Any / Unspecified</option>
                  <option value="onsite">On-site</option>
                  <option value="hybrid">Hybrid</option>
                  <option value="remote">Remote</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Client Context (optional)
                </label>
                <textarea
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  rows={2}
                  placeholder="Target domain, urgency, or must-have tools..."
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <label className="flex items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-700">
                <input
                  type="checkbox"
                  checked={requirePlanApproval}
                  onChange={(e) => setRequirePlanApproval(e.target.checked)}
                  className="rounded border-slate-300 text-indigo-600"
                />
                <span>Pause to review Search Plan before API calls</span>
              </label>

              <button
                type="submit"
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-60"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Running Agent...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Scout Talent Market
                  </>
                )}
              </button>
            </form>
          </div>

          {runState && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 text-xs text-slate-600 shadow-sm space-y-1.5">
              <div className="font-semibold text-slate-800">Thread Telemetry</div>
              <div>
                Thread ID: <code className="text-[11px]">{runState.thread_id}</code>
              </div>
              <div>
                Status:{" "}
                <span className="font-semibold text-slate-900">{runState.status}</span>
              </div>
              <div>
                Postings gathered:{" "}
                <span className="font-semibold text-slate-900">
                  {runState.trace.postings_count}
                </span>{" "}
                (dupes removed: {runState.trace.duplicates_removed}, retries:{" "}
                {runState.trace.retry_count})
              </div>
            </div>
          )}
        </section>

        {/* Right Column: HITL Pauses OR Market Brief */}
        <section className="lg:col-span-8 space-y-5">
          {error && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div>{error}</div>
            </div>
          )}

          {!runState && !loading && (
            <div className="flex min-h-[420px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
              <Briefcase className="mb-3 h-10 w-10 text-slate-300" />
              <h3 className="text-base font-semibold text-slate-800">
                Ready to generate a client-ready Market Brief
              </h3>
              <p className="mt-1 max-w-md text-sm text-slate-500">
                Enter a role and location on the left—or click one of the two test
                presets to see the direct path vs. the human-in-the-loop pause.
              </p>
            </div>
          )}

          {/* HITL PAUSE #1: CLARIFICATION */}
          {runState?.status === "interrupted" && intr?.type === "clarification" && (
            <div className="rounded-2xl border-2 border-amber-300 bg-white p-6 shadow-sm">
              <div className="mb-3 flex items-center gap-2 text-amber-700">
                <PauseCircle className="h-5 w-5" />
                <span className="text-xs font-bold uppercase tracking-wider">
                  Human-in-the-Loop Pause · Clarification Required
                </span>
              </div>
              <h3 className="text-lg font-semibold text-slate-900">
                Your request needs quick clarification before searching
              </h3>
              {intr.reasoning && (
                <p className="mt-1 text-sm text-slate-600">{intr.reasoning}</p>
              )}

              <form onSubmit={handleSubmitClarification} className="mt-5 space-y-4">
                {(intr.questions || []).map((q, idx) => (
                  <div key={q}>
                    <label className="mb-1.5 block text-sm font-medium text-slate-800">
                      {idx + 1}. {q}
                    </label>
                    <input
                      value={answers[q] || ""}
                      onChange={(e) =>
                        setAnswers((prev) => ({ ...prev, [q]: e.target.value }))
                      }
                      placeholder="Type your answer (or leave blank to let the agent pick sensible defaults)"
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-amber-500 focus:outline-none"
                    />
                  </div>
                ))}

                <button
                  type="submit"
                  disabled={loading}
                  className="inline-flex items-center gap-2 rounded-xl bg-amber-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-amber-700 disabled:opacity-60"
                >
                  {loading ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <RefreshCw className="h-4 w-4" />
                  )}
                  Resume Agent with Answers
                </button>
              </form>
            </div>
          )}

          {/* HITL PAUSE #2: SEARCH PLAN APPROVAL / EDIT */}
          {runState?.status === "interrupted" && intr?.type === "plan_approval" && (
            <div className="rounded-2xl border-2 border-indigo-300 bg-white p-6 shadow-sm">
              <div className="mb-3 flex items-center gap-2 text-indigo-700">
                <PauseCircle className="h-5 w-5" />
                <span className="text-xs font-bold uppercase tracking-wider">
                  Human-in-the-Loop Pause · Approve or Edit Search Plan
                </span>
              </div>
              <h3 className="text-lg font-semibold text-slate-900">
                Review the search plan before querying Adzuna
              </h3>
              {intr.search_plan?.rationale && (
                <p className="mt-1 text-sm text-slate-600">
                  {intr.search_plan.rationale}
                </p>
              )}

              <form onSubmit={handleApprovePlan} className="mt-5 space-y-4">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    Title Variants (comma-separated)
                  </label>
                  <input
                    value={planTitlesText}
                    onChange={(e) => setPlanTitlesText(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="col-span-2 sm:col-span-1">
                    <label className="mb-1 block text-xs font-medium text-slate-700">
                      Location
                    </label>
                    <input
                      value={planLocation}
                      onChange={(e) => setPlanLocation(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">
                      Country Code
                    </label>
                    <input
                      value={planCountry}
                      onChange={(e) => setPlanCountry(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">
                      Lookback (days)
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={90}
                      value={planDays}
                      onChange={(e) => setPlanDays(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">
                      Target Postings
                    </label>
                    <input
                      type="number"
                      min={10}
                      max={250}
                      value={planTarget}
                      onChange={(e) => setPlanTarget(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="submit"
                    disabled={loading}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
                  >
                    {loading ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <CheckCircle2 className="h-4 w-4" />
                    )}
                    Approve & Fetch Live Postings
                  </button>
                  <button
                    type="button"
                    disabled={loading}
                    onClick={handleRejectPlan}
                    className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
                  >
                    Reject Plan
                  </button>
                </div>
              </form>
            </div>
          )}

          {/* CANCELLED RUN */}
          {runState?.status === "cancelled" && (
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <h3 className="text-base font-semibold text-slate-900">
                Search Cancelled
              </h3>
              <p className="mt-1 text-sm text-slate-600">
                The SearchPlan was rejected before making any external Adzuna API calls. Adjust the request on the left to start a new run.
              </p>
            </div>
          )}

          {/* FINAL CLIENT-READY MARKET BRIEF */}
          {runState?.status === "completed" && brief && (
            <div className="space-y-5">
              {/* Header + Outlook + Export */}
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <div className="flex flex-wrap items-center gap-2.5">
                      <h2 className="text-xl font-bold text-slate-900">
                        {brief.role} · {brief.location}
                      </h2>
                      <span
                        className={`rounded-full border px-3 py-0.5 text-xs font-semibold ${outlookBadgeStyle(
                          brief.hiring_outlook.rating
                        )}`}
                      >
                        {brief.hiring_outlook.rating}
                      </span>
                    </div>
                    <p className="mt-1 text-sm font-medium text-slate-700">
                      {brief.hiring_outlook.reason}
                    </p>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => copyContent("md")}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <Copy className="h-3.5 w-3.5" />
                      {copiedType === "md" ? "Copied MD!" : "Copy MD"}
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadFile("md")}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <Download className="h-3.5 w-3.5" />
                      .md
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadFile("json")}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      <Download className="h-3.5 w-3.5" />
                      .json
                    </button>
                  </div>
                </div>

                <p className="mt-4 rounded-xl bg-slate-50 p-4 text-sm leading-relaxed text-slate-700">
                  {brief.summary}
                </p>
              </div>

              {/* KPI Strip */}
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="text-xs text-slate-500">Sample Analysed</div>
                  <div className="mt-1 text-2xl font-bold text-slate-900">
                    {brief.metrics.demand.relevant_postings}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {brief.metrics.demand.market_total_available
                      ? `of ~${brief.metrics.demand.market_total_available.toLocaleString()} live on Adzuna`
                      : `of ${brief.metrics.demand.total_fetched_unique} unique`}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="text-xs text-slate-500">Posted Last 14d</div>
                  <div className="mt-1 text-2xl font-bold text-slate-900">
                    {brief.metrics.demand.posted_last_14_days}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {brief.metrics.demand.posted_last_7_days} in last 7d
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="text-xs text-slate-500">Pay Disclosure</div>
                  <div className="mt-1 text-2xl font-bold text-slate-900">
                    {brief.metrics.compensation.disclosure_rate_pct}%
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {brief.metrics.compensation.disclosed_count} disclosed
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="text-xs text-slate-500">Median Annual Pay</div>
                  <div className="mt-1 text-lg font-bold text-slate-900">
                    {formatMoney(
                      brief.metrics.compensation.median_salary,
                      brief.currency
                    )}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {brief.metrics.compensation.disclosed_count >= 4
                      ? `IQR: ${formatMoney(brief.metrics.compensation.p25_salary, brief.currency)} – ${formatMoney(brief.metrics.compensation.p75_salary, brief.currency)}`
                      : brief.metrics.compensation.disclosed_count >= 2
                      ? `Range: ${formatMoney(brief.metrics.compensation.min_salary, brief.currency)} – ${formatMoney(brief.metrics.compensation.max_salary, brief.currency)}`
                      : brief.metrics.compensation.disclosed_count === 1
                      ? "1 disclosed posting"
                      : "Pay not disclosed"}
                  </div>
                </div>
              </div>

              {/* Insights */}
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h3 className="mb-3 text-sm font-semibold text-slate-900">
                  Evidence-Backed Insights
                </h3>
                <div className="space-y-3">
                  {brief.insights.map((ins, i) => (
                    <div
                      key={`${ins.dimension}-${i}`}
                      className="rounded-xl border border-slate-100 bg-slate-50 p-3.5"
                    >
                      <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                          {ins.dimension.replace("_", " ")}
                        </span>
                        <div className="flex items-center gap-2">
                          <span className="text-xs text-slate-500">
                            {ins.evidence_count} postings
                          </span>
                          <span
                            className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${confidenceBadgeStyle(
                              ins.confidence
                            )}`}
                          >
                            {ins.confidence} Confidence
                          </span>
                        </div>
                      </div>
                      <p className="text-sm text-slate-800">{ins.finding}</p>
                      {ins.caveat && (
                        <p className="mt-1 text-xs italic text-slate-500">
                          Caveat: {ins.caveat}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* Skills + Recommendations */}
              <div className="grid gap-5 md:grid-cols-2">
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="mb-3 text-sm font-semibold text-slate-900">
                    Top Requested Skills (Unique Postings)
                  </h3>
                  {brief.metrics.top_skills.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No skills extracted from postings.
                    </p>
                  ) : (
                    <div className="space-y-2.5">
                      {brief.metrics.top_skills.slice(0, 8).map((s) => (
                        <div key={s.skill}>
                          <div className="mb-1 flex justify-between text-xs">
                            <span className="font-medium text-slate-800">
                              {s.skill}
                            </span>
                            <span className="text-slate-500">
                              {s.posting_count} ({s.share_pct}%)
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                            <div
                              className="h-full rounded-full bg-indigo-500"
                              style={{ width: `${Math.min(100, s.share_pct)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Client Recommendations
                  </h3>
                  <div className="text-xs">
                    <span className="text-slate-500">Suggested Job Title:</span>
                    <div className="mt-0.5 text-sm font-semibold text-slate-900">
                      {brief.recommendations.suggested_job_title}
                    </div>
                  </div>
                  <div className="text-xs">
                    <span className="text-slate-500">Recommended Salary Band:</span>
                    <div className="mt-0.5 text-sm font-semibold text-slate-900">
                      {brief.recommendations.salary_band}
                    </div>
                  </div>
                  <div className="text-xs">
                    <span className="text-slate-500">Lead Skills for JD:</span>
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {brief.recommendations.top_skills_to_lead_with.map((sk) => (
                        <span
                          key={sk}
                          className="rounded-md bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700"
                        >
                          {sk}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3 text-xs text-slate-700">
                    <span className="font-semibold">Ad Positioning Tip: </span>
                    {brief.recommendations.positioning_tip}
                  </div>
                </div>
              </div>

              {/* Run Notes & Audit Trail */}
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <button
                  type="button"
                  onClick={() => setShowRunNotes((v) => !v)}
                  className="flex w-full items-center justify-between text-sm font-semibold text-slate-900"
                >
                  <span>Run Notes & Grounding Audit Trail</span>
                  {showRunNotes ? (
                    <ChevronUp className="h-4 w-4 text-slate-400" />
                  ) : (
                    <ChevronDown className="h-4 w-4 text-slate-400" />
                  )}
                </button>

                {showRunNotes && (
                  <div className="mt-4 space-y-2.5 text-xs text-slate-600">
                    {brief.run_notes.run_timestamp_utc && (
                      <div>
                        <span className="font-semibold text-slate-800">Timestamp (UTC):</span>{" "}
                        {brief.run_notes.run_timestamp_utc}
                      </div>
                    )}
                    <div>
                      <span className="font-semibold text-slate-800">Counts:</span>{" "}
                      {brief.run_notes.raw_postings_fetched} raw fetched ·{" "}
                      {brief.run_notes.duplicates_removed} duplicates ·{" "}
                      {brief.run_notes.irrelevant_removed ?? 0} irrelevant filtered ·{" "}
                      {brief.run_notes.postings_analysed} analysed ·{" "}
                      {brief.run_notes.retries_performed} retries
                    </div>
                    {brief.run_notes.irrelevant_examples && brief.run_notes.irrelevant_examples.length > 0 && (
                      <div>
                        <span className="font-semibold text-slate-800">Filtered off-target titles:</span>{" "}
                        {brief.run_notes.irrelevant_examples.join(", ")}
                      </div>
                    )}
                    <div>
                      <span className="font-semibold text-slate-800">
                        Confidence thresholds:
                      </span>{" "}
                      {brief.run_notes.confidence_thresholds_used}
                    </div>
                    {brief.run_notes.questions_asked.length > 0 && (
                      <div>
                        <span className="font-semibold text-slate-800">
                          Clarification Q&A:
                        </span>
                        <ul className="mt-1 list-disc pl-5 space-y-1">
                          {brief.run_notes.questions_asked.map((q, idx) => (
                            <li key={q}>
                              {q} →{" "}
                              <span className="font-medium text-slate-800">
                                {brief.run_notes.answers_given[idx] || "(defaulted)"}
                              </span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {brief.run_notes.broadening_steps.length > 0 && (
                      <div>
                        <span className="font-semibold text-slate-800">
                          Broadening steps:
                        </span>{" "}
                        {brief.run_notes.broadening_steps.join(" | ")}
                      </div>
                    )}
                    {brief.run_notes.assumptions.length > 0 && (
                      <div>
                        <span className="font-semibold text-slate-800">
                          Assumptions:
                        </span>
                        <ul className="mt-1 list-disc pl-5">
                          {brief.run_notes.assumptions.map((a) => (
                            <li key={a}>{a}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {brief.run_notes.api_warnings.length > 0 && (
                      <div className="rounded-lg bg-amber-50 p-2.5 text-amber-800">
                        <span className="font-semibold">Warnings:</span>{" "}
                        {brief.run_notes.api_warnings.join(" | ")}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
