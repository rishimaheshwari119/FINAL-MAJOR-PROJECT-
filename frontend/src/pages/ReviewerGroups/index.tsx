import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AlertTriangle, Copy, Info, Users } from 'lucide-react';
import { getReviewerGroups } from '../../services/api';
import { ReviewerGroup, ReviewerGroupsResponse } from '../../types';
import { errorMessage, formatPercent } from '../../utils/format';

const SIGNAL_NAMES: Record<string, string> = {
  extreme: 'Extreme ratings',
  together: 'Reviewed at the same time',
  coverage: 'Everyone reviewed the same products',
  focus: 'Reviewed little else',
};
const STAR_COLORS: Record<number, string> = {
  5: 'bg-red-500 text-white',
  4: 'bg-orange-200 text-orange-900',
  3: 'bg-gray-200 text-gray-700',
  2: 'bg-violet-200 text-violet-900',
  1: 'bg-violet-600 text-white',
};
const range = (n: number) => Array.from({ length: n }, (_, i) => i + 1);

const Tile: React.FC<{ value: string; label: string }> = ({ value, label }) => (
  <div className="bg-white border border-gray-200 rounded-lg p-5 shadow-sm">
    <p className="text-3xl font-bold tracking-tight text-gray-900 tabular-nums">{value}</p>
    <p className="text-sm text-gray-600 mt-1">{label}</p>
  </div>
);

function reason(group: ReviewerGroup): string {
  const days = Math.round(group.median_spread_days);
  const time = `Their reviews of one product typically appear ${days < 1 ? 'on the same day' : `within ${days} ${days === 1 ? 'day' : 'days'}`}`;
  if (group.copied_text > 0 && group.flagged) {
    return `${formatPercent(group.copied_text, 0)} of their reviews use exactly the same words as another member's. ${time}.`;
  }
  const stars = `${formatPercent(group.five_star, 0)} of their ratings give 5 stars`;
  if (group.flagged) return `${group.members} people reviewed the same ${group.targets} products, and ${stars}. ${time}.`;
  return `Linked by shared products, but the pattern is not extreme: ${stars}, and they reviewed ${group.targets} different products.`;
}

const Detail: React.FC<{ group: ReviewerGroup; signals: Record<string, string> }> = ({ group, signals }) => {
  const reviewers = Math.max(...group.reviews.map((r) => r.reviewer));
  const products = Math.max(...group.reviews.map((r) => r.product));
  const cell = new Map(group.reviews.map((r) => [`${r.reviewer}-${r.product}`, r]));
  const cut = reviewers < group.members || products < group.targets;

  return (
    <section aria-label={`Group ${group.group_id}`} className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-6 min-w-0">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-lg font-bold text-gray-900">Group {group.group_id}</h3>
          <span className={`px-3 py-1 rounded-full border text-xs font-semibold ${group.flagged ? 'bg-red-100 text-red-800 border-red-200' : 'bg-gray-100 text-gray-700 border-gray-200'}`}>
            {group.flagged ? 'Suspicious' : 'Not flagged'}
          </span>
        </div>
        <p className="text-sm text-gray-700 mt-2">{reason(group)}</p>
        <p className="text-sm text-gray-500 mt-1">
          {group.first_review} to {group.last_review} · {formatPercent(group.verified, 0)} verified purchases
        </p>
      </div>

      <div>
        <h4 className="text-sm font-bold text-gray-900">Why this score</h4>
        <ul className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-4">
          {Object.entries(group.signals).map(([name, value]) => (
            <li key={name} title={signals[name]} className="text-sm text-gray-800">
              <span className="flex justify-between gap-3">
                {SIGNAL_NAMES[name] ?? name}
                <span className="font-semibold tabular-nums">{formatPercent(value, 0)}</span>
              </span>
              <span className="mt-1.5 block h-2 rounded-full bg-gray-100" aria-hidden="true">
                <span className="block h-full rounded-full bg-blue-500" style={{ width: `${value * 100}%` }} />
              </span>
            </li>
          ))}
        </ul>
      </div>

      <div>
        <h4 className="text-sm font-bold text-gray-900">Who reviewed what</h4>
        <p className="text-sm text-gray-600 mt-0.5">Each square is one review, with its stars and date.</p>
        <div className="mt-3 overflow-x-auto">
          <table className="border-separate border-spacing-1 text-xs">
            <thead>
              <tr className="text-gray-500">
                <th />
                {range(products).map((p) => <th key={p} className="px-1 pb-1 font-medium whitespace-nowrap">Product {p}</th>)}
              </tr>
            </thead>
            <tbody>
              {range(reviewers).map((r) => (
                <tr key={r}>
                  <th className="pr-3 text-left font-medium text-gray-600 whitespace-nowrap">Reviewer {r}</th>
                  {range(products).map((p) => {
                    const review = cell.get(`${r}-${p}`);
                    return (
                      <td key={p} className={`h-11 min-w-[5.25rem] rounded-md text-center ${review ? STAR_COLORS[review.rating] : 'bg-gray-50'}`}>
                        {review && (
                          <>
                            <span className="block font-bold">{review.rating} ★</span>
                            <span className="block text-[11px] leading-tight tabular-nums">{review.date}</span>
                          </>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {cut && <p className="text-sm text-gray-500 mt-2">Showing the most active part of {group.members} reviewers and {group.targets} products.</p>}
      </div>
    </section>
  );
};

const Results: React.FC<{ data: ReviewerGroupsResponse }> = ({ data }) => (
  <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
    <section className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4 overflow-x-auto">
      <div>
        <h3 className="text-base font-bold text-gray-900">How well does it work?</h3>
        <p className="text-sm text-gray-600 mt-1">
          Nobody knows which real groups were paid. So we hid {data.hidden_test[0]?.hidden_groups} made-up groups among the real reviews
          at each level of disguise, and counted how many the program flagged.
        </p>
      </div>
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-gray-500 border-b border-gray-200">
            <th className="py-2.5 pr-3 font-medium">Disguise</th>
            <th className="py-2.5 px-3 font-medium text-right">Linked together</th>
            <th className="py-2.5 px-3 font-medium text-right">Flagged</th>
            <th className="py-2.5 pl-3 w-1/3" />
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {data.hidden_test.map((t) => (
            <tr key={t.disguise} className="border-b border-gray-100 text-gray-800">
              <td className="py-3 pr-3">{formatPercent(t.disguise, 0)}</td>
              <td className="py-3 px-3 text-right">{formatPercent(t.found, 0)}</td>
              <td className="py-3 px-3 text-right font-semibold">{formatPercent(t.flagged, 0)}</td>
              <td className="py-3 pl-3" aria-hidden="true">
                <span className="block h-2 rounded-full bg-gray-100">
                  <span className="block h-full rounded-full bg-blue-500" style={{ width: `${t.flagged * 100}%` }} />
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-sm text-gray-600">
        False alarm test: we dealt all reviews out to random people {data.shuffled.runs} times. {data.shuffled.flagged} groups were
        flagged, and the highest score was {data.shuffled.highest_score}.
      </p>
    </section>

    <section className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4 overflow-x-auto">
      <div>
        <h3 className="text-base font-bold text-gray-900">How do these groups behave?</h3>
        <p className="text-sm text-gray-600 mt-1">
          The groups that were not flagged give fewer 5-star ratings and almost never have verified purchases. They look like people
          who get free products through an official programme, which is allowed.
        </p>
      </div>
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-gray-500 border-b border-gray-200">
            {['Reviews from', '5 stars', '1 star', 'Verified', 'Typical length'].map((h, i) => (
              <th key={h} className={`py-2.5 font-medium ${i ? 'pl-3 text-right' : 'pr-3'}`}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {data.behaviour.map((b) => (
            <tr key={b.reviews_from} className="border-b border-gray-100 text-gray-800">
              <td className="py-3 pr-3">{b.reviews_from}</td>
              {[b.five_star, b.one_star, b.verified].map((share, i) => (
                <td key={i} className="py-3 pl-3 text-right">{formatPercent(share, 0)}</td>
              ))}
              <td className="py-3 pl-3 text-right">{Math.round(b.median_words)} words</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  </div>
);

export const ReviewerGroupsPage: React.FC = () => {
  const { data, error } = useQuery({ queryKey: ['groups'], queryFn: getReviewerGroups });
  const [selected, setSelected] = useState<number | null>(null);
  const [showAll, setShowAll] = useState(false);
  if (error) return <p role="alert" className="text-sm text-red-700">{errorMessage(error, 'Could not load the groups.')}</p>;
  if (!data) return <p className="text-sm text-gray-600">Loading the reviewer groups...</p>;

  const flagged = data.groups.filter((g) => g.flagged);
  const listed = showAll ? [...flagged, ...data.groups.filter((g) => !g.flagged)] : flagged;
  const current = listed.find((g) => g.group_id === selected) ?? listed[0];

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <div>
        <h2 className="text-lg font-bold text-gray-900">Extremist reviewer groups</h2>
        <p className="text-sm text-gray-600 mt-1">
          People who gave extreme ratings to the same products, found in {data.reviews.toLocaleString('en-US')} real Amazon beauty reviews.
        </p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Tile value={data.reviewers.toLocaleString('en-US')} label="reviewers checked" />
        <Tile value={String(data.groups.length)} label="groups that share products" />
        <Tile value={String(flagged.length)} label="suspicious groups" />
        <Tile value={String(flagged.reduce((n, g) => n + g.members, 0))} label="reviewers in them" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[17rem_minmax(0,1fr)] gap-6 items-start">
        <div className="bg-white border border-gray-200 rounded-lg p-3 shadow-sm">
          <ul className="space-y-1">
            {listed.map((group) => (
              <li key={group.group_id}>
                <button
                  type="button"
                  aria-pressed={group === current}
                  onClick={() => setSelected(group.group_id)}
                  className={`w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-md text-left transition-colors ${group === current ? 'bg-blue-50 ring-1 ring-blue-200' : 'hover:bg-gray-50'}`}
                >
                  <span className="min-w-0">
                    <span className="flex items-center gap-1.5 text-sm font-semibold text-gray-900">
                      {group.flagged ? <AlertTriangle size={14} className="text-red-600 shrink-0" /> : <Users size={14} className="text-gray-400 shrink-0" />}
                      Group {group.group_id}
                    </span>
                    <span className="block text-xs text-gray-600">{group.members} people, {group.targets} products</span>
                    {group.flagged && group.copied_text >= data.flag_copied && (
                      <span className="mt-0.5 inline-flex items-center gap-1 text-xs text-red-700"><Copy size={11} /> Copied reviews</span>
                    )}
                  </span>
                  <span className={`text-lg font-bold tabular-nums ${group.flagged ? 'text-red-700' : 'text-gray-500'}`}>{Math.round(group.score)}</span>
                </button>
              </li>
            ))}
          </ul>
          <button type="button" onClick={() => setShowAll(!showAll)} className="mt-2 w-full px-3 py-2 text-sm font-medium text-blue-700 hover:bg-blue-50 rounded-md">
            {showAll ? 'Show only suspicious groups' : `Show all ${data.groups.length} groups`}
          </button>
        </div>
        {current && <Detail group={current} signals={data.signals} />}
      </div>

      <Results data={data} />

      <p className="flex items-start gap-2 text-sm text-gray-600">
        <Info size={16} className="shrink-0 mt-0.5 text-gray-400" />
        A group is flagged when its score reaches {data.flag_score}, or when {formatPercent(data.flag_copied, 0)} of its reviews copy another
        member&apos;s text. That makes it worth a closer look. It does not prove that anyone was paid, so all names are hidden. Source: {data.source}.
      </p>
    </div>
  );
};
