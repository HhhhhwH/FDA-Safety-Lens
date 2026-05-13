import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ClipboardList,
  Database,
  FileText,
  Loader2,
  Play,
  Search,
  ShieldAlert,
  Sparkles
} from "lucide-react";
import "./styles.css";

type Mode = "auto" | "drug" | "food" | "device";
type Workflow = "standard" | "domain";

type TimelineEvent = {
  step: string;
  status: "pending" | "running" | "success" | "warning" | "error";
  detail: string;
  artifact?: string | null;
};

type ApiQuery = {
  endpoint: string;
  search: string;
  limit?: number;
  count?: string;
  used_api_key: boolean;
  url: string;
};

type Chart = {
  title: string;
  kind: string;
  filename: string;
  url: string;
};

type RunResult = {
  run_id: string;
  mode?: string;
  user_query?: string;
  prompt?: string;
  parsed_intent?: {
    domain: string;
    input_type: string;
    analysis_focus: string[];
    candidate_count: number;
    include_clinical_trials: boolean;
  };
  agents?: string[];
  candidates?: string[] | { name: string; source: string; reason?: string }[];
  resolutions?: {
    input_name: string;
    valid: boolean;
    resolved_name?: string | null;
    generic_names?: string[];
    brand_names?: string[];
    label_warning_summary?: string;
    source?: string;
    reason?: string;
  }[];
  drug_metrics?: {
    drug: string;
    input_name: string;
    returned_records: number;
    total_matches?: number | null;
    top_reactions: { label: string; count: number }[];
    serious_distribution: Record<string, number>;
    label_warning_summary: string;
    clinical_trials_count?: number | null;
  }[];
  parsed_tasks?: Record<string, unknown>[];
  child_results?: Record<string, unknown>[];
  failed_tasks?: Record<string, unknown>[];
  query_summary?: {
    user_query: string;
    mode: string;
    endpoint: string;
    search_query: string;
    limit: number;
    returned_records: number;
    total_matches?: number | null;
    used_api_key: boolean;
  };
  api_queries?: ApiQuery[];
  timeline: TimelineEvent[];
  key_findings?: string[];
  charts?: Chart[];
  evidence_table?: Record<string, unknown>[];
  limitations?: string[];
  safety_notice?: string;
  report_markdown?: string;
  analysis?: Record<string, unknown>;
  message?: string;
};

const API_BASE = "";

function App() {
  const [workflow, setWorkflow] = useState<Workflow>("domain");
  const [query, setQuery] = useState("ibuprofen adverse events");
  const [domainQuery, setDomainQuery] = useState("糖尿病用药");
  const [mode, setMode] = useState<Mode>("auto");
  const [deviceSubmode, setDeviceSubmode] = useState<"auto" | "event" | "recall">("auto");
  const [limit, setLimit] = useState(100);
  const [candidateLimit, setCandidateLimit] = useState(5);
  const [limitPerDrug, setLimitPerDrug] = useState(50);
  const [includeTrials, setIncludeTrials] = useState(true);
  const [dateStart, setDateStart] = useState("");
  const [dateEnd, setDateEnd] = useState("");
  const [timeline, setTimeline] = useState<TimelineEvent[]>([]);
  const [result, setResult] = useState<RunResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  const summaryItems = useMemo(() => {
    if (result?.parsed_intent) {
      const validCount = (result.resolutions || []).filter((item) => item.valid).length;
      return [
        ["Workflow", "Domain Radar"],
        ["Domain", result.parsed_intent.domain],
        ["Valid drugs", `${validCount}`],
        ["API calls", String(result.api_queries?.length || 0)],
        ["Trials", result.parsed_intent.include_clinical_trials ? "Included" : "Skipped"]
      ];
    }
    const summary = result?.query_summary;
    if (!summary) return [];
    return [
      ["Mode", summary.mode],
      ["Endpoint", summary.endpoint],
      ["Returned", String(summary.returned_records)],
      ["Total matches", summary.total_matches ?? "N/A"],
      ["API key", summary.used_api_key ? "Configured" : "No key mode"]
    ];
  }, [result]);

  async function runLens() {
    setRunning(true);
    setError("");
    setResult(null);
    setTimeline([{ step: "Run requested", status: "running", detail: workflow === "domain" ? "Preparing Domain Drug Radar workflow" : "Preparing FDA Safety Lens workflow" }]);
    const endpoint = workflow === "domain" ? "/api/domain-radar/stream" : "/api/runs/stream";
    const payload =
      workflow === "domain"
        ? {
            query: domainQuery,
            candidate_limit: candidateLimit,
            limit_per_drug: limitPerDrug,
            top_n: 8,
            include_clinical_trials: includeTrials,
            language: "zh-CN"
          }
        : {
            query,
            mode,
            device_submode: deviceSubmode,
            limit,
            date_start: dateStart ? dateStart.replaceAll("-", "") : null,
            date_end: dateEnd ? dateEnd.replaceAll("-", "") : null,
            language: "zh-CN"
          };
    try {
      const response = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!response.ok || !response.body) throw new Error(`API request failed: ${response.status}`);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) handleStreamLine(line);
      }
      if (buffer.trim()) handleStreamLine(buffer);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  function handleStreamLine(line: string) {
    if (!line.trim()) return;
    const data = JSON.parse(line);
    if (data.type === "timeline") {
      setTimeline((items) => [...items, data.event]);
    } else if (data.type === "final") {
      setResult(data.result);
      setTimeline(data.result.timeline || []);
    } else if (data.type === "error") {
      setError(data.detail);
      if (data.result) {
        setResult(data.result);
        setTimeline(data.result.timeline || []);
      }
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">openFDA + public news data radar</p>
          <h1>FDA Safety Lens</h1>
        </div>
        <div className="status-strip">
          <span>FDA + public news APIs</span>
          <span>No medical advice</span>
          <span>Evidence first</span>
        </div>
      </header>

      <section className="workspace">
        <aside className="query-pane">
          <div className="pane-title">
            <Search size={18} />
            <h2>{workflow === "domain" ? "Domain Radar Query" : "Query"}</h2>
          </div>
          <div className="workflow-toggle" aria-label="Workflow">
            <button className={workflow === "domain" ? "active" : ""} onClick={() => setWorkflow("domain")} type="button">
              <Sparkles size={16} />
              Domain Radar
            </button>
            <button className={workflow === "standard" ? "active" : ""} onClick={() => setWorkflow("standard")} type="button">
              <FileText size={16} />
              Standard Brief
            </button>
          </div>
          {workflow === "domain" ? (
            <>
              <label>
                领域、场景或药物类别
                <textarea value={domainQuery} onChange={(e) => setDomainQuery(e.target.value)} />
              </label>
              <label>
                Candidate drugs
                <select value={candidateLimit} onChange={(e) => setCandidateLimit(Number(e.target.value))}>
                  <option value={3}>3</option>
                  <option value={5}>5</option>
                  <option value={8}>8</option>
                  <option value={10}>10</option>
                </select>
              </label>
              <label>
                Event records per drug
                <select value={limitPerDrug} onChange={(e) => setLimitPerDrug(Number(e.target.value))}>
                  <option value={25}>25</option>
                  <option value={50}>50</option>
                  <option value={100}>100</option>
                  <option value={200}>200</option>
                </select>
              </label>
              <label className="check-row">
                <input type="checkbox" checked={includeTrials} onChange={(e) => setIncludeTrials(e.target.checked)} />
                Query ClinicalTrials.gov registrations
              </label>
            </>
          ) : (
            <>
              <label>
                Search text
                <textarea value={query} onChange={(e) => setQuery(e.target.value)} />
              </label>
              <label>
                Query type
                <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
                  <option value="auto">Auto</option>
                  <option value="drug">Drug</option>
                  <option value="food">Food</option>
                  <option value="device">Device</option>
                </select>
              </label>
              {mode === "device" && (
                <label>
                  Device mode
                  <select value={deviceSubmode} onChange={(e) => setDeviceSubmode(e.target.value as "auto" | "event" | "recall")}>
                    <option value="auto">Auto</option>
                    <option value="event">Event</option>
                    <option value="recall">Recall</option>
                  </select>
                </label>
              )}
              <label>
                Limit
                <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
                  <option value={25}>25</option>
                  <option value={100}>100</option>
                  <option value={500}>500</option>
                </select>
              </label>
              <div className="date-grid">
                <label>
                  Start
                  <input type="date" value={dateStart} onChange={(e) => setDateStart(e.target.value)} />
                </label>
                <label>
                  End
                  <input type="date" value={dateEnd} onChange={(e) => setDateEnd(e.target.value)} />
                </label>
              </div>
            </>
          )}
          <button className="run-button" onClick={runLens} disabled={running || !(workflow === "domain" ? domainQuery : query).trim()}>
            {running ? <Loader2 className="spin" size={18} /> : <Play size={18} />}
            {workflow === "domain" ? "Generate radar report" : "Generate brief"}
          </button>
          {error && <p className="error">{error}</p>}
        </aside>

        <section className="timeline-pane">
          <div className="pane-title">
            <Database size={18} />
            <h2>Tool Execution Timeline</h2>
          </div>
          <ol className="timeline">
            {timeline.map((item, index) => (
              <li key={`${item.step}-${index}`} className={item.status}>
                <span className="marker">{item.status === "running" ? <Loader2 className="spin" size={15} /> : <CheckCircle2 size={15} />}</span>
                <div>
                  <strong>{item.step}</strong>
                  <p>{item.detail}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>

        <aside className="brief-pane">
          <div className="pane-title">
            <FileText size={18} />
            <h2>Safety Brief</h2>
          </div>
          {result?.mode === "ambiguous" ? (
            <Ambiguous result={result} />
          ) : result?.message && !result?.query_summary ? (
            <RunError result={result} />
          ) : result?.parsed_intent ? (
            <DomainBrief result={result} />
          ) : result ? (
            <Brief result={result} />
          ) : (
            <div className="empty">
              <ShieldAlert size={28} />
              <p>Run a query to generate a public safety brief with evidence, charts, limitations, and safety notice.</p>
            </div>
          )}
        </aside>
      </section>

      {result?.parsed_intent && <DomainDetails result={result} />}

      <section className="summary-band">
        {summaryItems.map(([label, value]) => (
          <div className="metric" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </section>

      <section className="lower-grid">
        <div className="charts-area">
          <div className="pane-title">
            <BarChart3 size={18} />
            <h2>Visual Summary</h2>
          </div>
          <div className="chart-grid">
            {(result?.charts || []).map((chart) => (
              <figure key={chart.filename}>
                <img src={chart.url} alt={chart.title} />
                <figcaption>{chart.title}</figcaption>
              </figure>
            ))}
          </div>
        </div>
        <div className="notice-area">
          <div className="pane-title">
            <AlertTriangle size={18} />
            <h2>Limitations</h2>
          </div>
          <p className="notice">{result?.safety_notice || "Safety notice will appear after a successful run."}</p>
          <ul>
            {(result?.limitations || []).map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </section>

      <section className="tables">
        <Evidence rows={result?.evidence_table || []} domain={!!result?.parsed_intent} />
        <ApiDetails queries={result?.api_queries || []} />
      </section>
    </main>
  );
}

function RunError({ result }: { result: RunResult }) {
  return (
    <div className="brief">
      <h3>Run failed</h3>
      <p>{result.message}</p>
      {!!result.failed_tasks?.length && (
        <>
          <h3>Failed Tasks</h3>
          <ul>
            {result.failed_tasks.map((item, index) => (
              <li key={index}>{String(item.error || "Task failed")}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function Brief({ result }: { result: RunResult }) {
  return (
    <div className="brief">
      <h3>Key Findings</h3>
      <ul>
        {(result.key_findings || []).map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
      <h3>Report</h3>
      <pre>{result.report_markdown}</pre>
    </div>
  );
}

function DomainBrief({ result }: { result: RunResult }) {
  return (
    <div className="brief">
      <h3>Parsed Domain</h3>
      <p>{result.parsed_intent?.domain}</p>
      <h3>Analysis Focus</h3>
      <ul>
        {(result.parsed_intent?.analysis_focus || []).map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
      <h3>Report</h3>
      <pre>{result.report_markdown}</pre>
    </div>
  );
}

function Ambiguous({ result }: { result: RunResult }) {
  return (
    <div className="brief">
      <h3>Classification needed</h3>
      <p>{result.message}</p>
      <ul>
        {(result.candidates || []).map((item, index) => (
          <li key={index}>{typeof item === "string" ? item : item.name}</li>
        ))}
      </ul>
    </div>
  );
}

function DomainDetails({ result }: { result: RunResult }) {
  return (
    <section className="domain-grid">
      <div className="domain-panel">
        <div className="pane-title">
          <Sparkles size={18} />
          <h2>Parsed Intent</h2>
        </div>
        <dl className="intent-list">
          <div>
            <dt>Input</dt>
            <dd>{result.user_query}</dd>
          </div>
          <div>
            <dt>Domain</dt>
            <dd>{result.parsed_intent?.domain}</dd>
          </div>
          <div>
            <dt>Target</dt>
            <dd>{result.parsed_intent?.input_type}</dd>
          </div>
        </dl>
      </div>
      <div className="domain-panel">
        <div className="pane-title">
          <ClipboardList size={18} />
          <h2>Candidate Drugs</h2>
        </div>
        <div className="chip-list">
          {(result.candidates || []).map((item, index) =>
            typeof item === "string" ? (
              <span key={index}>{item}</span>
            ) : (
              <span key={item.name}>{item.name}<small>{item.source}</small></span>
            )
          )}
        </div>
      </div>
      <div className="domain-panel wide">
        <div className="pane-title">
          <CheckCircle2 size={18} />
          <h2>Official Source Validation</h2>
        </div>
        <div className="validation-list">
          {(result.resolutions || []).map((item) => (
            <div className={item.valid ? "valid" : "invalid"} key={item.input_name}>
              <strong>{item.input_name}</strong>
              <span>{item.valid ? item.resolved_name || "validated" : "not validated"}</span>
              <small>{item.reason}</small>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

function Evidence({ rows, domain }: { rows: Record<string, unknown>[]; domain: boolean }) {
  if (domain) {
    return (
      <div className="table-block">
        <h2>Evidence Table</h2>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Drug</th>
                <th>Returned</th>
                <th>Total</th>
                <th>Top reactions</th>
                <th>Serious</th>
                <th>Label warning</th>
                <th>Trials</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => (
                <tr key={`${row.drug}-${index}`}>
                  <td>{String(row.drug || "")}</td>
                  <td>{String(row.returned_records ?? "")}</td>
                  <td>{String(row.total_matches ?? "N/A")}</td>
                  <td>{String(row.top_reactions || "")}</td>
                  <td>{String(row.serious_distribution || "")}</td>
                  <td>{String(row.label_warning_summary || "")}</td>
                  <td>{String(row.clinical_trials_count ?? "N/A")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }
  return (
    <div className="table-block">
      <h2>Evidence Table</h2>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Record ID</th>
              <th>Date</th>
              <th>Product</th>
              <th>Detail</th>
              <th>Category</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={`${row.record_id}-${index}`}>
                <td>{String(row.record_id || "")}</td>
                <td>{String(row.date || "")}</td>
                <td>{String(row.product || "")}</td>
                <td>{String(row.detail || "")}</td>
                <td>{String(row.category || "")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ApiDetails({ queries }: { queries: ApiQuery[] }) {
  return (
    <div className="table-block">
      <h2>API Query Details</h2>
      <div className="api-list">
        {queries.map((query, index) => (
          <div className="api-row" key={`${query.endpoint}-${index}`}>
            <span>{query.endpoint}</span>
            <code>{query.search || query.count}</code>
            <small>limit: {query.limit || "count"} | api key: {query.used_api_key ? "yes" : "no"}</small>
          </div>
        ))}
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
