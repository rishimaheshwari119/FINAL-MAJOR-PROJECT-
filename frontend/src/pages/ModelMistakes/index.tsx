import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { getErrorSummary } from '../../services/api';
import { MistakeGroup } from '../../types';
import { errorMessage, formatPercent, formatPoints, formatValue } from '../../utils/format';

const Card: React.FC<{ title: string; value: string; note: string }> = ({ title, value, note }) => (
  <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
    <span className="text-xs text-gray-500 font-semibold">{title}</span>
    <p className="text-2xl font-bold font-mono text-gray-900 mt-1">{value}</p>
    <p className="text-xs text-gray-600 mt-0.5">{note}</p>
  </div>
);

const Mistakes: React.FC<{ title: string; summary: string; wrong: string; right: string; reason: string; group: MistakeGroup }> = ({
  title, summary, wrong, right, reason, group,
}) => (
  <section className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4 overflow-x-auto">
    <div>
      <h3 className="text-base font-bold text-gray-900">{title}: {group.count}</h3>
      <p className="text-xs text-gray-600 mt-0.5">
        {summary} The human review rule catches {group.sent_to_review} of them.
      </p>
    </div>
    <table className="w-full text-sm tabular-nums">
      <thead>
        <tr className="text-left text-gray-500 border-b border-gray-200">
          <th className="py-2 pr-3 font-semibold">Where they differ most (medians)</th>
          <th className="py-2 px-3 font-semibold text-right">{wrong}</th>
          <th className="py-2 pl-3 font-semibold text-right">{right}</th>
        </tr>
      </thead>
      <tbody>
        {group.differences.map((d) => (
          <tr key={d.label} className="border-b border-gray-100 text-gray-800">
            <td className="py-2 pr-3">{d.label}</td>
            <td className="py-2 px-3 text-right font-mono">{formatValue(d.wrong)}</td>
            <td className="py-2 pl-3 text-right font-mono">{formatValue(d.right)}</td>
          </tr>
        ))}
      </tbody>
    </table>
    <div className="space-y-2">
      <h4 className="text-xs font-bold text-gray-900">The most confident mistakes</h4>
      {group.examples.map((example) => (
        <div key={example.product_ID} className="p-3 bg-gray-50 border border-gray-200 rounded-lg text-xs text-gray-800">
          <strong>#{example.product_ID}</strong> scored {formatPercent(example.p_fake)}. {reason}{' '}
          {example.reasons
            .map((r) => `${r.label.toLowerCase()} ${formatValue(r.value)}, typical ${formatValue(r.typical_value)} (${formatPoints(r.effect)})`)
            .join('; ')}
          .
        </div>
      ))}
    </div>
  </section>
);

export const ModelMistakesPage: React.FC = () => {
  const { data, error } = useQuery({ queryKey: ['errors'], queryFn: getErrorSummary });
  if (error) return <p role="alert" className="text-sm text-red-700">{errorMessage(error, 'Could not load the mistakes.')}</p>;
  if (!data) return <p className="text-sm text-gray-600">Loading the model&apos;s mistakes...</p>;

  const { human_review: review, votes, holdout_products: total } = data;
  const models = Math.max(0, ...votes.map((v) => v.fake_votes));
  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      <div>
        <h2 className="text-lg font-bold text-gray-900">Where the model is wrong</h2>
        <p className="text-sm text-gray-600 mt-1">
          Results of calibrated XGBoost, the default model, on {total} test products it never saw in training.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <Card title="Correct" value={formatPercent(data.correct / total)} note={`${data.correct} of ${total} products`} />
        {review && (
          <>
            <Card
              title="Correct when it decides itself"
              value={formatPercent(review.holdout_accuracy_decided)}
              note={`After sending ${formatPercent(review.holdout_review_share)} of products to a person`}
            />
            <Card
              title="Correct on the ones it hands over"
              value={formatPercent(review.holdout_accuracy_reviewed)}
              note="Close to a coin toss, so a person should decide"
            />
          </>
        )}
      </div>

      <Mistakes
        title="Missed fakes"
        summary="Products that bought fake reviews but were called genuine."
        wrong="Missed"
        right="Caught"
        reason="What kept the score low:"
        group={data.missed_fakes}
      />
      <Mistakes
        title="False alarms"
        summary="Genuine products that were called fake."
        wrong="False alarms"
        right="Correctly cleared"
        reason="What pushed the score up:"
        group={data.false_alarms}
      />

      {votes.length > 0 && (
        <section className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-3 overflow-x-auto">
          <div>
            <h3 className="text-base font-bold text-gray-900">When {models} models vote</h3>
            <p className="text-xs text-gray-600 mt-0.5">Agreement is a good sign but not proof: some fakes are missed by every model.</p>
          </div>
          <table className="w-full text-sm tabular-nums">
            <thead>
              <tr className="text-left text-gray-500 border-b border-gray-200">
                <th className="py-2 pr-3 font-semibold">Models that say fake</th>
                <th className="py-2 px-3 font-semibold text-right">Products</th>
                <th className="py-2 pl-3 font-semibold text-right">Really fake</th>
              </tr>
            </thead>
            <tbody>
              {votes.map((v) => (
                <tr key={v.fake_votes} className="border-b border-gray-100 text-gray-800">
                  <td className="py-2 pr-3">{v.fake_votes} of {models}</td>
                  <td className="py-2 px-3 text-right font-mono">{v.products}</td>
                  <td className="py-2 pl-3 text-right font-mono">{v.really_fake} ({formatPercent(v.really_fake / v.products, 0)})</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
};
