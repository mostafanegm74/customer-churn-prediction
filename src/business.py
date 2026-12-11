"""Turn churn probabilities into a retention decision.

Assumptions (edit them to match a real business):
- A retention offer costs OFFER_COST per contacted customer.
- It keeps SAVE_RATE of the customers who were really about to leave.
- A kept customer is worth MONTHS_KEPT months of their monthly charge.
"""
import numpy as np

OFFER_COST = 80.0
SAVE_RATE = 0.30
MONTHS_KEPT = 12


def net_savings(y_true, contact, monthly_charges):
    """Money saved by the campaign minus what the offers cost."""
    y_true, contact, monthly = map(np.asarray, (y_true, contact, monthly_charges))
    saved = (SAVE_RATE * MONTHS_KEPT * monthly * (contact & (y_true == 1))).sum()
    return float(saved - OFFER_COST * contact.sum())


def best_threshold(y_true, proba, monthly_charges):
    """Threshold with the highest net savings, and the curve behind it."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve = [net_savings(y_true, np.asarray(proba) >= t, monthly_charges) for t in grid]
    i = int(np.argmax(curve))
    return float(grid[i]), grid, np.array(curve)
