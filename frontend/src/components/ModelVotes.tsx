import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { getModelVotes } from '../services/api';
import { errorMessage, formatPercent } from '../utils/format';

/** Five algorithms judge the same product; loaded on request because TabICLv2 takes seconds. */
export const ModelVotes: React.FC<{ productId: number }> = ({ productId }) => {
  const { data, error, isFetching, refetch } = useQuery({
    queryKey: ['votes', productId],
    queryFn: () => getModelVotes(productId),
    enabled: false,
  });
  const past = data?.same_split_on_holdout;

  return (
    <section aria-label="Model vote" className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-bold text-gray-900">Do other models agree?</h3>
          <p className="text-xs text-gray-600 mt-0.5">Five different algorithms judge this product.</p>
        </div>
        {!data && (
          <button
            type="button"
            onClick={() => refetch()}
            disabled={isFetching}
            className="text-xs px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white font-medium"
          >
            {isFetching ? 'Asking the models (up to 10 seconds)...' : 'Ask five models'}
          </button>
        )}
      </div>
      {error && <p role="alert" className="text-xs text-red-700">{errorMessage(error, 'The vote failed.')}</p>}
      {data && (
        <>
          <p className="text-sm text-gray-900">
            <strong>{data.fake_votes} of {data.votes.length}</strong> models say fake.
            {past && (
              <span className="text-gray-600">
                {' '}On the {past.products} test products with this same vote, {past.really_fake} (
                {formatPercent(past.really_fake / past.products, 0)}) were really fake.
              </span>
            )}
          </p>
          <ul className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            {data.votes.map((vote) => (
              <li
                key={vote.model_name}
                className={`rounded-lg border p-3 ${vote.votes_fake ? 'bg-red-50 border-red-200' : 'bg-emerald-50 border-emerald-200'}`}
              >
                <span className="block text-xs text-gray-700">{vote.label}</span>
                <span className="block text-lg font-bold font-mono text-gray-900">{formatPercent(vote.p_fake)}</span>
                <span className="text-xs font-semibold text-gray-800">{vote.votes_fake ? 'Fake' : 'Genuine'}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
};
