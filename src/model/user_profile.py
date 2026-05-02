def get_user_profile(age, income, horizon, investment_amount):

    def get_user_risk(age, income):

        if age < 30:
            return 5 if income > 800000 else 4
        elif age < 40:
            return 4 if income > 800000 else 3
        elif age < 50:
            return 3
        elif age < 60:
            return 2
        elif age < 70:
            return 1
        else:
            return 0

    risk = get_user_risk(age, income)

    # Investment style
    if age < 30:
        style = 2
    elif age < 50:
        style = 1
    else:
        style = 0

    # Horizon
    if horizon > 7:
        horizon_score = 2
    elif horizon > 3:
        horizon_score = 1
    else:
        horizon_score = 0

    # Capacity
    ratio = investment_amount / income

    if ratio > 0.5:
        capacity = 2
    elif ratio > 0.2:
        capacity = 1
    else:
        capacity = 0

    return risk, style, horizon_score, capacity