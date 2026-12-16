"""
RL Agent Interface

Your agent MUST define a class called 'Agent' with these two methods.
This is the interface the server expects when evaluating your submission.
"""

import random


class Agent:
    def __init__(self):
        """
        Initialize your agent here.
        Set up any Q-tables, parameters, or data structures you need.
        """
        self.q_table = {}
        self.gamma = 0.2
        self.alpha = 0.1
        self.epsilon = 0.01
        self.epsilon_decay = 0.995
        self.actions = []
        
        tutor_costs = [0, 5, 15, 30, 50]
        counselor_costs = [0, 5, 10, 15, 20]
        food_costs = [0, 3, 6, 9, 12]
        

        for tutor in range(4):
            for counselor in range(5):
                for food in range(5):
                    total_cost = tutor_costs[tutor] + counselor_costs[counselor] + food_costs[food]
                    if total_cost <= 50:
                        self.actions.append((tutor, counselor, food))
        

    def act(self, state: dict) -> dict:
        """
        Given the current state, return an action.

        state keys:
            n_at_risk:    int   — current number of at-risk students
            avg_studytime: float — average study time level in cohort
            avg_absences: float — average absences in cohort
            avg_health:   float — average health score (1-5)
            round:        int   — current round (0-9)
            budget:       int   — budget per round (50)

        Must return a dict with integer levels 0-4:
            {"tutor": int, "counselor": int, "food": int}

        Cost table:
            tutor:     [0, 5, 15, 30, 50]
            counselor: [0, 5, 10, 15, 20]
            food:      [0, 3,  6,  9, 12]

        Total cost must not exceed budget (50), or you get a -5 penalty.
        """
        key = self.state_to_key(state)
        if key not in self.q_table:
            self.q_table[key] = {action: 0.0 for action in self.actions}
        row = self.q_table[key]
        if random.random() < self.epsilon:
            tutor, counselor, food = random.choice(self.actions)
            return {"tutor": tutor, "counselor": counselor, "food": food}
        
        else:
            best = max(row, key=row.get)
            if row[best] <= 0: # if this row has no positive q values yet, decide action based on current needs
                tutor, counselor, food = self._decide_default_action(state)
            else:
                tutor, counselor, food = best

        return {"tutor": tutor, "counselor": counselor, "food": food}
    
    
    def _decide_default_action(self, state: dict) -> tuple:
        """Decide action based on current needs. Default when no positive q values yet."""
        tutor = 3 if state["avg_studytime"] < 2.5 else 2
        counselor = 3 if state["avg_absences"] > 6 else 2
        food = 3 if state["avg_health"] < 3 else 2
        tutor_costs = [0, 5, 15, 30, 50]
        counselor_costs = [0, 5, 10, 15, 20]
        food_costs = [0, 3, 6, 9, 12]
        while tutor_costs[tutor] + counselor_costs[counselor] + food_costs[food] > 50:
            if food > 2:
                food -= 1
            elif counselor > 2:
                counselor -= 1
            elif tutor > 2:
                tutor -= 1
            else:
                break
        return (tutor, counselor, food)
    
    

    def update(self, state: dict, action: dict, reward: float, next_state: dict, done: bool):
        """
        Learn from a transition.

        Called after each step with:
            state:      the state before the action
            action:     the action you took
            reward:     the reward received. This mainly reflects reduction
                        in at-risk students, plus a smaller bonus for lowering
                        overall cohort risk. Matching resources to the visible
                        cohort needs matters; blind spending and mismatched
                        allocations can underperform badly. Over-budget actions
                        still receive -5.
            next_state: the resulting state
            done:       True if this was the last round
        """
        key = self.state_to_key(state)
        if key not in self.q_table:
            self.q_table[key] = {a: 0.0 for a in self.actions}
        row = self.q_table[key]
        action_key = (action["tutor"], action["counselor"], action["food"])
        if done:
            best_next = 0.0
        else:
            next_key = self.state_to_key(next_state)
            if next_key not in self.q_table:
                self.q_table[next_key] = {a: 0.0 for a in self.actions}
            next_row = self.q_table[next_key]
            best_next = max(next_row.values())
        old_q = row[action_key]
        row[action_key] = old_q + self.alpha * (reward + self.gamma * best_next - old_q)
        if done:
            self.epsilon = max(0.005, self.epsilon * self.epsilon_decay)
    
    def state_to_key(self, state: dict) -> tuple:
        """ Given a state, return a key for the Q-table, grouping numerical values into buckets with value ranges"""
        n_at_risk = state['n_at_risk'] // 5
        avg_studytime = state['avg_studytime'] // 1
        avg_absences = state['avg_absences'] // 4
        avg_health = state['avg_health'] // 1
        round = state['round']
        budget = state['budget']
        return (n_at_risk, avg_studytime, avg_absences, avg_health)
