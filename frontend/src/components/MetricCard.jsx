import React from 'react';

const MetricCard = ({ label, value, detail, icon: Icon, trend }) => {
  return (
    <div className="glass-panel metric-card">
      <div className="metric-header">
        <div className="icon-wrapper">
          <Icon size={18} />
        </div>
        {trend && (
          <span className={`trend ${trend > 0 ? 'positive' : 'negative'}`}>
            {trend > 0 ? '+' : ''}{trend}%
          </span>
        )}
      </div>
      <div className="metric-content">
        <span className="label">{label}</span>
        <span className="value">{value}</span>
        <span className="detail">{detail}</span>
      </div>
    </div>
  );
};

export default MetricCard;
