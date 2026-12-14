export type WorkMode = "remote" | "hybrid" | "onsite" | "any";
export type ConfidenceLevel = "High" | "Medium" | "Low";
export type HiringOutlookRating = "Favourable" | "Competitive" | "Hard to fill";

export interface HiringRequest {
  role: string;
  location: string;
  seniority?: string | null;
  work_mode?: WorkMode | null;
  currency?: string | null;
  notes?: string | null;
}

export interface SearchPlan {
  title_variants: string[];
  location: string;
  country_code: string;
  date_days: number;
  target_postings: number;
  rationale: string;
}

export interface MarketInsight {
  dimension: "demand" | "compensation" | "skills" | "market_dynamics";
  finding: string;
  confidence: ConfidenceLevel;
  evidence_count: number;
  caveat?: string | null;
}

export interface BriefRecommendations {
  suggested_job_title: string;
  salary_band: string;
  top_skills_to_lead_with: string[];
  positioning_tip: string;
}

export interface HiringOutlook {
  rating: HiringOutlookRating;
  reason: string;
}

export interface SkillCount {
  skill: string;
  posting_count: number;
  share_pct: number;
}

export interface EmployerCount {
  company: string;
  posting_count: number;
}

export interface CompensationStats {
  currency: string;
  period: "annual";
  disclosed_count: number;
  total_relevant: number;
  disclosure_rate_pct: number;
  min_salary: number | null;
  p25_salary: number | null;
  median_salary: number | null;
  p75_salary: number | null;
  max_salary: number | null;
  predicted_excluded_count: number;
  outliers_excluded_count?: number;
}

export interface DemandStats {
  relevant_postings: number;
  total_fetched_unique: number;
  market_total_available?: number | null;
  irrelevant_removed_count?: number;
  irrelevant_examples?: string[];
  posted_last_7_days: number;
  posted_last_14_days: number;
  posted_last_30_days: number;
  unknown_date_count: number;
  top_employers: EmployerCount[];
}

export interface MergedAnalysis {
  demand: DemandStats;
  compensation: CompensationStats;
  top_skills: SkillCount[];
  themes: string[];
  relevant_posting_ids: string[];
}

export interface RunNotes {
  run_timestamp_utc?: string;
  questions_asked: string[];
  answers_given: string[];
  raw_postings_fetched: number;
  duplicates_removed: number;
  irrelevant_removed?: number;
  irrelevant_examples?: string[];
  market_total_available?: number | null;
  postings_analysed: number;
  retries_performed: number;
  broadening_steps: string[];
  confidence_thresholds_used: string;
  assumptions: string[];
  api_warnings: string[];
}

export interface MarketBrief {
  role: string;
  location: string;
  currency: string;
  summary: string;
  insights: MarketInsight[];
  recommendations: BriefRecommendations;
  hiring_outlook: HiringOutlook;
  metrics: MergedAnalysis;
  run_notes: RunNotes;
}

export interface InterruptPayload {
  type: "clarification" | "plan_approval";
  questions?: string[];
  reasoning?: string;
  current_request?: HiringRequest;
  search_plan?: SearchPlan;
  resolved_request?: HiringRequest;
}

export interface RunTraceSummary {
  resolved_request?: HiringRequest | null;
  search_plan?: SearchPlan | null;
  postings_count: number;
  raw_postings_fetched: number;
  duplicates_removed: number;
  retry_count: number;
  tool_calls_log: Array<Record<string, unknown>>;
  fetch_errors: string[];
}

export interface RunStatusResponse {
  thread_id: string;
  status: "interrupted" | "completed" | "cancelled";
  interrupt_payload?: InterruptPayload | null;
  brief?: MarketBrief | null;
  brief_markdown?: string | null;
  trace: RunTraceSummary;
}

export interface HealthResponse {
  status: string;
  gemini_configured: boolean;
  adzuna_configured: boolean;
  models: {
    fast: string;
    synth: string;
    fallback: string;
  };
}
