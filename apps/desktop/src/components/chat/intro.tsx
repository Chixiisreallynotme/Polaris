import { useState } from 'react'
import { useStore } from '@nanostores/react'

import { requestComposerFocus, requestComposerInsert } from '@/app/chat/composer/focus'
import { PolarisStar } from '@/components/brand/polaris-star'
import { Codicon } from '@/components/ui/codicon'
import { capitalize, normalize } from '@/lib/text'
import { cn } from '@/lib/utils'
import { $somaTelemetry, openSomaDrawer } from '@/store/soma-telemetry'

import introCopyJsonl from './intro-copy.jsonl?raw'

type IntroCopy = {
  headline: string
  body: string
}

type IntroCopyRecord = IntroCopy & {
  personality: string
}

export type IntroProps = {
  personality?: string
  seed?: number
}

const NEUTRAL_PERSONALITIES = new Set(['', 'default', 'none', 'neutral'])

const FALLBACK_COPY: IntroCopy[] = [
  {
    headline: 'What are we moving today?',
    body: "Send a bug, branch, plan, or rough idea. I'll inspect the repo and turn it into the next concrete step."
  },
  {
    headline: "What's on your mind?",
    body: "Bring the code, question, or stuck part. I'll read the room before making changes."
  },
  {
    headline: 'What should Polaris look at?',
    body: "Send the task, failing path, or half-formed plan. I'll help turn it into action."
  },
  {
    headline: 'Where should we start?',
    body: "Bring the problem, goal, or file. I'll inspect first and keep the next step concrete."
  },
  {
    headline: 'What needs attention?',
    body: "Send the context you have. I'll help sort it into a plan or a fix."
  }
]

interface CapabilityChip {
  title: string
  description: string
  prompt: string
  icon: string
  accent: string
}

const CAPABILITY_CHIPS: CapabilityChip[] = [
  {
    title: 'System Architecture & SOMA',
    description: 'Inspect 5D Euler-Maruyama SDEs, biophysical monoamines, and Damasio reranking.',
    prompt: 'Analyze the active SOMA homeostatic state, 5D Euler-Maruyama SDEs, and Damasio somatic marker memory reranking.',
    icon: 'pulse',
    accent: 'text-cyan-400 group-hover:text-cyan-300'
  },
  {
    title: 'Security & Cybernetic Firewall',
    description: 'Audit quarantine isolation layers and verify adversarial injection defenses.',
    prompt: 'Review cybernetic firewall quarantine layers and verify prompt injection defenses.',
    icon: 'shield',
    accent: 'text-amber-400 group-hover:text-amber-300'
  },
  {
    title: 'Theory of Mind & Stylometry',
    description: 'Evaluate user cognitive load and calibrate response conciseness and depth.',
    prompt: 'Audit user cognitive load metrics and calibrate response conciseness and technical depth.',
    icon: 'symbol-method',
    accent: 'text-purple-400 group-hover:text-purple-300'
  },
  {
    title: 'Autonomous Mission Loop',
    description: 'Engage Ralph autonomous execution loop on active user stories in prd.json.',
    prompt: 'Engage Ralph autonomous execution loop on active user stories in prd.json.',
    icon: 'rocket',
    accent: 'text-emerald-400 group-hover:text-emerald-300'
  }
]

function normalizeKey(value?: string): string {
  return normalize(value)
}

function titleize(value: string): string {
  return value
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map(capitalize)
    .join(' ')
}

function isIntroCopyRecord(value: unknown): value is IntroCopyRecord {
  if (!value || typeof value !== 'object') {
    return false
  }

  const record = value as Record<string, unknown>

  return (
    typeof record.personality === 'string' &&
    typeof record.headline === 'string' &&
    typeof record.body === 'string' &&
    Boolean(record.personality.trim()) &&
    Boolean(record.headline.trim()) &&
    Boolean(record.body.trim())
  )
}

function parseIntroCopy(raw: string): Record<string, IntroCopy[]> {
  const byPersonality: Record<string, IntroCopy[]> = {}

  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim()

    if (!trimmed) {
      continue
    }

    try {
      const parsed: unknown = JSON.parse(trimmed)

      if (!isIntroCopyRecord(parsed)) {
        continue
      }

      const key = normalizeKey(parsed.personality)
      byPersonality[key] ??= []
      byPersonality[key].push({
        headline: parsed.headline.trim(),
        body: parsed.body.trim()
      })
    } catch {
      // Bad generated copy should not break the whole desktop app.
    }
  }

  return byPersonality
}

const INTRO_COPY_BY_PERSONALITY = parseIntroCopy(introCopyJsonl)

function neutralCopy(): IntroCopy[] {
  return INTRO_COPY_BY_PERSONALITY.none || INTRO_COPY_BY_PERSONALITY.default || FALLBACK_COPY
}

function fallbackCopyForPersonality(personalityKey: string): IntroCopy[] {
  if (NEUTRAL_PERSONALITIES.has(personalityKey)) {
    return neutralCopy()
  }

  const label = titleize(personalityKey)

  return [
    {
      headline: `${label} mode is on. What should we work on?`,
      body: "Send the task, file, or rough idea. I'll use your configured voice and keep the work grounded in this repo."
    },
    {
      headline: `What does ${label} Polaris need to see?`,
      body: "Bring the context or the stuck part. I'll adapt to your configured personality."
    },
    {
      headline: `${label} mode is ready.`,
      body: "Send the problem, file, or idea. I'll follow the personality you've configured."
    },
    {
      headline: `What should ${label} Polaris tackle?`,
      body: "Drop the task here. I'll keep the work grounded in the repo."
    },
    {
      headline: 'Where should we begin?',
      body: `Give me the context and I'll answer in ${label} mode.`
    }
  ]
}

function pickCopy(copies: IntroCopy[], seed = 0): IntroCopy {
  return copies[Math.abs(seed) % copies.length] || FALLBACK_COPY[0]
}

function resolveCopy(personality?: string, seed?: number): IntroCopy {
  const personalityKey = normalizeKey(personality)

  const copies = NEUTRAL_PERSONALITIES.has(personalityKey)
    ? INTRO_COPY_BY_PERSONALITY[personalityKey] || neutralCopy()
    : INTRO_COPY_BY_PERSONALITY[personalityKey] || fallbackCopyForPersonality(personalityKey)

  return pickCopy(copies, seed)
}

export function Intro({ personality, seed }: IntroProps) {
  const [mountSeed] = useState(() => Math.floor(Math.random() * 100000))
  const copy = resolveCopy(personality, mountSeed + (seed ?? 0))
  const soma = useStore($somaTelemetry)

  const handleChipClick = (promptText: string) => {
    requestComposerInsert(promptText, { mode: 'block' })
    requestComposerFocus('active')
  }

  const mode = soma.active_mode || 'DEFAULT'
  const isCrisis = mode === 'CRISIS' || Boolean(soma.cold_iron_tripped)
  const isSeek = mode === 'SEEK'
  const isFatigue = mode === 'FATIGUE'
  const isDeepWork = mode === 'DEEP_WORK'

  const pillColorClass = isCrisis
    ? 'border-red-500/40 bg-red-500/10 text-red-400 hover:bg-red-500/20'
    : isSeek
      ? 'border-amber-500/40 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20'
      : isFatigue
        ? 'border-yellow-500/40 bg-yellow-500/10 text-yellow-300 hover:bg-yellow-500/20'
        : isDeepWork
          ? 'border-blue-500/40 bg-blue-500/10 text-blue-300 hover:bg-blue-500/20'
          : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300 hover:bg-cyan-500/20'

  const dotColorClass = isCrisis
    ? 'bg-red-500'
    : isSeek
      ? 'bg-amber-400'
      : isFatigue
        ? 'bg-yellow-400'
        : isDeepWork
          ? 'bg-blue-400'
          : 'bg-cyan-400'

  return (
    <div
      className="flex w-full min-w-0 flex-col items-center justify-center px-4 py-8 text-center text-muted-foreground sm:px-6 lg:px-8 select-none"
      data-slot="aui_intro"
    >
      <div className="w-full max-w-2xl flex flex-col items-center">
        {/* Mascot: 8-Point Rounded Star with breathing luminescence */}
        <div className="relative mb-5 flex items-center justify-center">
          <div className="absolute -inset-3 rounded-full bg-cyan-500/15 blur-xl transition-opacity duration-1000" />
          <PolarisStar
            className="animate-polaris-breathe relative"
            fill="#F8E9D4"
            glow
            glowColor="#00F0FF"
            size={56}
          />
        </div>

        {/* Display Typography & Sovereign Identity */}
        <div className="flex flex-col items-center gap-1.5 mb-3">
          <h1 className="text-3xl sm:text-4xl font-bold tracking-[0.24em] text-foreground/95 uppercase pl-[0.24em] font-sans">
            POLARIS
          </h1>
          <p className="text-xs uppercase tracking-[0.22em] text-foreground/60 font-semibold">
            PAUL — Sovereign Autonomous Companion
          </p>
        </div>

        {/* SOMA Interoception Stance Pill */}
        <button
          className={cn(
            'pointer-events-auto cursor-pointer inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full text-xs font-mono font-medium border backdrop-blur-md transition-[transform,background-color,border-color] duration-200 [transition-timing-function:var(--ease-fluid-spring)] hover:scale-105 active:scale-95 mb-4 shadow-sm',
            pillColorClass
          )}
          onClick={() => openSomaDrawer()}
          aria-label="Open SOMA Interoceptive Cockpit"
          type="button"
        >
          <span className="relative flex h-2 w-2">
            <span
              className={cn(
                'animate-ping absolute inline-flex h-full w-full rounded-full opacity-75',
                dotColorClass
              )}
            />
            <span className={cn('relative inline-flex rounded-full h-2 w-2', dotColorClass)} />
          </span>
          <span>{mode}</span>
          <span className="text-foreground/40">·</span>
          <span>{`V: ${soma.valence >= 0 ? '+' : ''}${soma.valence.toFixed(2)}`}</span>
          <span className="text-foreground/40">·</span>
          <span>{`A: ${soma.arousal.toFixed(2)}`}</span>
        </button>

        {/* Rotating intro body copy */}
        <p className="m-0 text-center text-xs leading-relaxed text-muted-foreground/80 max-w-md mb-6">
          {copy.body}
        </p>

        {/* Emil Kowalski Obsidian Glassmorphism Capability Chips */}
        <div className="pointer-events-auto grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full max-w-xl text-left">
          {CAPABILITY_CHIPS.map(chip => (
            <button
              className="group relative flex flex-col items-start p-3.5 rounded-2xl bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.08] hover:border-cyan-500/30 backdrop-blur-md cursor-pointer select-none transition-[transform,background-color,border-color,box-shadow] duration-200 [transition-timing-function:var(--ease-fluid-spring)] hover:-translate-y-0.5 active:scale-[0.97] hover:shadow-[0_8px_24px_rgba(0,0,0,0.3)] text-left"
              key={chip.title}
              onClick={() => handleChipClick(chip.prompt)}
              type="button"
            >
              <div className="flex items-center justify-between w-full mb-1">
                <div className="flex items-center gap-2">
                  <Codicon className={cn('text-sm', chip.accent)} name={chip.icon} />
                  <span className="text-xs font-semibold text-foreground/90 tracking-tight group-hover:text-cyan-300 transition-colors">
                    {chip.title}
                  </span>
                </div>
                <Codicon
                  className="text-xs text-foreground/30 group-hover:text-cyan-400 group-hover:translate-x-0.5 transition-all duration-150"
                  name="chevron-right"
                />
              </div>
              <p className="text-[11px] leading-tight text-muted-foreground line-clamp-2">
                {chip.description}
              </p>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
