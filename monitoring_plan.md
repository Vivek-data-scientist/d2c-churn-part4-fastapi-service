# Monitoring Plan and Responsible Use

## What To Track After Deployment

- **Data drift:** recency, frequency, monetary value, return rate, support-ticket count, web/app activity, campaign clicks, city tier, loyalty tier, and acquisition channel.
- **Prediction distribution:** average churn probability, high-risk share, segment-level score movement, and sudden spikes in predicted churn.
- **Business outcomes:** contacted customers, conversion/repeat purchase, incremental lift versus holdout, campaign cost, gross margin, opt-outs, and complaint escalation.
- **API reliability:** request volume, latency, validation errors, 4xx/5xx errors, model-load failures, and payload schema changes from the CRM.
- **Retraining triggers:** material drop in precision/recall, calibration drift, new product categories, pricing changes, campaign policy changes, or a major acquisition-channel mix shift.

## Responsible Use

Use the API to prioritize helpful retention actions, not to punish or deprioritize customers. A high churn score should trigger appropriate outreach, service recovery, or experimentation with a holdout group.

The retention team should not use the score to deny refunds, reduce customer support quality, make financial/credit decisions, or send repeated discount messages to customers who have not consented to marketing.

## Human Review

Customers with high predicted risk plus recent support friction or high return rates should be reviewed by support before a promotional offer is sent. This prevents discounts from masking service or product-fit issues.
