def health_stability_index(sleep, activity, risk):
    """
    Health Stability Index (HSI)
    Higher value = better health stability
    """

    sleep_score = sleep / 10
    activity_score = activity / 10
    risk_score = 1 - risk

    hsi = (
        0.3 * sleep_score +
        0.3 * activity_score +
        0.4 * risk_score
    )

    return round(hsi, 3)