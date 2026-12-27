import React from 'react';
import { AlertTriangle, CheckCircle, UserSearch } from 'lucide-react';
import { Decision } from '../types';

const STYLES = {
  FAKE: { text: 'Likely fake', icon: AlertTriangle, color: 'bg-red-100 text-red-800 border-red-200' },
  GENUINE: { text: 'Likely genuine', icon: CheckCircle, color: 'bg-emerald-100 text-emerald-800 border-emerald-200' },
  REVIEW: { text: 'Needs human review', icon: UserSearch, color: 'bg-amber-100 text-amber-900 border-amber-200' },
};

export const DecisionBadge: React.FC<{ decision: Decision }> = ({ decision }) => {
  const { text, icon: Icon, color } = STYLES[decision];
  return (
    <span className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full border text-xs font-semibold whitespace-nowrap ${color}`}>
      <Icon size={13} className="shrink-0" />
      {text}
    </span>
  );
};
