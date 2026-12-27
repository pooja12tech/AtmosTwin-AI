import { useState } from "react";
import { Bot, Send, Sparkles, X } from "lucide-react";
import { api } from "../api";
import type { PolicyInput } from "../types";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  provider?: string;
  tools?: string[];
}

interface ChatDrawerProps {
  open: boolean;
  onClose: () => void;
  selectedStationId: string;
  activePolicy: PolicyInput;
}

const STARTER_PROMPTS = [
  "Why is PM2.5 at its current level here and what are the +24h SHAP drivers?",
  "Recommend an equity-aware policy bundle within a ₹4500 Cr budget.",
  "How does my active What-If policy impact CO2e vs equity-weighted PM2.5?",
];

export function ChatDrawer({ open, onClose, selectedStationId, activePolicy }: ChatDrawerProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "assistant",
      content:
        "I am AtmosTwin AI's tool-grounded policy assistant. Ask about station 72h forecasts, SHAP drivers, upwind wind-graph transport, CO2e inventory, or NSGA-II equity policy bundles.",
      provider: "grounded_ready",
      tools: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);

  if (!open) return null;

  const sendMessage = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || sending) return;
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setSending(true);
    try {
      const res = await api.chat({
        message: trimmed,
        station_id: selectedStationId,
        policy: activePolicy,
        max_budget_inr_crore: 4500,
        max_mobility_loss_pct: 20,
      });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.reply,
          provider: res.provider,
          tools: res.tool_calls_used,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Error querying /chat backend: ${err instanceof Error ? err.message : String(err)}`,
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-slate-800 bg-slate-950/95 shadow-2xl backdrop-blur-xl">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Bot className="h-5 w-5 text-emerald-400" />
          <div>
            <h3 className="text-sm font-bold text-white">Grounded AI Reasoning Assistant</h3>
            <p className="text-[11px] text-slate-400">Station context: {selectedStationId}</p>
          </div>
        </div>
        <button
          onClick={onClose}
          aria-label="Close AI chat"
          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Starter Prompts */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-800/80 px-4 py-2.5">
        {STARTER_PROMPTS.map((q) => (
          <button
            key={q}
            onClick={() => void sendMessage(q)}
            className="flex items-center gap-1 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-left text-[11px] text-slate-300 transition hover:border-emerald-500/50 hover:text-emerald-200"
          >
            <Sparkles className="h-3 w-3 shrink-0 text-emerald-400" />
            <span className="line-clamp-1">{q}</span>
          </button>
        ))}
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`rounded-xl p-3 text-xs leading-relaxed ${
              m.role === "user"
                ? "ml-8 border border-cyan-500/30 bg-cyan-500/15 text-cyan-50"
                : "mr-4 border border-slate-800 bg-slate-900/90 text-slate-200"
            }`}
          >
            <div className="whitespace-pre-wrap">{m.content}</div>
            {m.role === "assistant" && (m.provider || (m.tools && m.tools.length > 0)) && (
              <div className="mt-2 flex flex-wrap items-center gap-1 border-t border-slate-800 pt-1.5 text-[10px] text-slate-400">
                {m.provider && (
                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300">
                    {m.provider}
                  </span>
                )}
                {m.tools?.map((t) => (
                  <span key={t} className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-300">
                    {t}
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}
        {sending && <div className="text-xs text-slate-400">Retrieving live tool metrics…</div>}
      </div>

      {/* Input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void sendMessage(input);
        }}
        className="flex items-center gap-2 border-t border-slate-800 p-3"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about forecasts, SHAP drivers, CO2e, or equity…"
          className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={sending || !input.trim()}
          className="rounded-lg bg-emerald-500 p-2 text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
        >
          <Send className="h-4 w-4" />
        </button>
      </form>
    </div>
  );
}
