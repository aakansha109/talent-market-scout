import type { HealthResponse, HiringRequest, RunStatusResponse } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export async function startScoutRun(payload: {
  request: HiringRequest;
  user_id: string;
  require_plan_approval: boolean;
}): Promise<RunStatusResponse> {
  return requestJson<RunStatusResponse>("/api/runs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function resumeScoutRun(
  threadId: string,
  resumeData: unknown
): Promise<RunStatusResponse> {
  return requestJson<RunStatusResponse>(`/api/runs/${threadId}/resume`, {
    method: "POST",
    body: JSON.stringify({ resume_data: resumeData }),
  });
}

export async function getUserPreferences(
  userId: string
): Promise<{ user_id: string; preferences: Record<string, string> }> {
  return requestJson(`/api/preferences/${encodeURIComponent(userId)}`);
}

export async function saveUserPreferences(
  userId: string,
  patch: { currency?: string; work_mode?: string }
): Promise<{ user_id: string; preferences: Record<string, string> }> {
  return requestJson(`/api/preferences/${encodeURIComponent(userId)}`, {
    method: "PUT",
    body: JSON.stringify(patch),
  });
}
