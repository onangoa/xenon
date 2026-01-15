import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_PATH = DATA_DIR / "customers.csv"

rng = np.random.default_rng(42)

N_CUSTOMERS = 1200
MONTHS = pd.date_range("2023-01-01", "2024-12-01", freq="MS")

CONTRACTS = ["month_to_month", "one_year", "two_year"]
CONTRACT_P = [0.45, 0.35, 0.20]
SERVICES = ["fiber", "dsl", "none"]
SERVICE_P = [0.50, 0.35, 0.15]
PAYMENTS = ["credit_card", "bank_transfer", "mobile_money", "cheque"]
REGIONS = ["north", "south", "east", "west", "central"]
TIERS = ["basic", "standard", "premium"]
TIER_P = [0.30, 0.45, 0.25]
TIER_PRICE = {"basic": 15.0, "standard": 35.0, "premium": 60.0}


def churn_probability(tenure, contract, monthly_charges, tickets, complaints,
                      days_since_login, price_increase_pct, auto_pay):
    z = -3.2
    z += 1.1 * (contract == "month_to_month") - 0.5 * (contract == "two_year")
    z += 0.8 * (tenure < 9) - 0.006 * tenure
    z += (monthly_charges - 35.0) / 25.0
    z += 0.35 * tickets
    z += 0.5 * complaints
    z += 0.04 * days_since_login
    z += 0.03 * price_increase_pct
    z -= 0.5 * auto_pay
    return 1.0 / (1.0 + np.exp(-z))


def generate_customers():
    rows = []
    for cust in range(N_CUSTOMERS):
        tenure0 = int(rng.integers(1, 48))
        contract = rng.choice(CONTRACTS, p=CONTRACT_P)
        service = rng.choice(SERVICES, p=SERVICE_P)
        payment = rng.choice(PAYMENTS)
        region = rng.choice(REGIONS)
        tier = rng.choice(TIERS, p=TIER_P)
        auto_pay = int(rng.random() < 0.55)

        for month in MONTHS:
            tenure = tenure0 + month_offset(month)
            monthly_charges = round(
                TIER_PRICE[tier] * (1 + 0.002 * tenure) * float(rng.normal(1.0, 0.08)), 2
            )
            price_increase_pct = float(rng.choice([0.0, 0.0, 0.0, 0.0, 5.0, 8.0, 12.0]))
            tickets = int(rng.poisson(0.4 + (0.6 if contract == "month_to_month" else 0.0)))
            complaints = int(rng.poisson(0.15))
            days_since_login = int(rng.exponential(5.0))
            sessions = max(1.0, rng.normal(25.0 - 0.08 * days_since_login, 6.0))
            open_rate = float(np.clip(rng.normal(0.35, 0.15), 0.0, 1.0))

            p = churn_probability(tenure, contract, monthly_charges, tickets, complaints,
                                  days_since_login, price_increase_pct, auto_pay)
            p = float(np.clip(p + rng.normal(0.0, 0.02), 0.001, 0.999))
            churn = int(rng.random() < p)

            rows.append({
                "customer_id": cust + 1,
                "snapshot_date": month.date(),
                "tenure_months": tenure,
                "contract_type": contract,
                "payment_method": payment,
                "internet_service": service,
                "plan_tier": tier,
                "auto_pay": auto_pay,
                "monthly_charges": monthly_charges,
                "price_increase_pct": price_increase_pct,
                "support_tickets_90d": tickets,
                "complaints_12m": complaints,
                "days_since_login": days_since_login,
                "avg_session_minutes": round(float(sessions), 1),
                "email_open_rate": round(open_rate, 3),
                "region": region,
                "churn": churn,
            })

    df = pd.DataFrame(rows)

    ticket_mask = rng.random(len(df)) < 0.04
    df.loc[ticket_mask, "support_tickets_90d"] = np.nan
    open_mask = rng.random(len(df)) < 0.05
    df.loc[open_mask, "email_open_rate"] = np.nan
    return df


def month_offset(month):
    return (month.year - 2023) * 12 + (month.month - 1)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_customers()
    df.to_csv(OUT_PATH, index=False)
    cutoff = pd.Timestamp("2024-10-01")
    test = df[pd.to_datetime(df["snapshot_date"]) >= cutoff]
    print(f"wrote {OUT_PATH}")
    print(f"rows: {len(df)}  overall churn rate: {df['churn'].mean():.3f}")
    print(f"test rows (>= 2024-10-01): {len(test)}  churn rate: {test['churn'].mean():.3f}")


if __name__ == "__main__":
    main()
