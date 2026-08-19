# policy_iteration.py
"""Volume 2: Policy Function Iteration.
Will Martin
Section 2
4/16/2025
"""

import numpy as np
import gymnasium as gym
from gymnasium import wrappers

# Intialize P for test example
#Left =0
#Down = 1
#Right = 2
#Up= 3

P = {s: {a: [] for a in range(4)} for s in range(4)}
P[0][0] = [(0, 0, 0, False)]
P[0][1] = [(1, 2, -1, False)]
P[0][2] = [(1, 1, 0, False)]
P[0][3] = [(0, 0, 0, False)]
P[1][0] = [(1, 0, -1, False)]
P[1][1] = [(1, 3, 1, True)]
P[1][2] = [(0, 0, 0, False)]
P[1][3] = [(0, 0, 0, False)]
P[2][0] = [(0, 2, -1, False)]
P[2][1] = [(0, 2, -1, False)]
P[2][2] = [(1, 3, 1, True)]
P[2][3] = [(1, 0, 0, False)]
P[3][0] = [(0, 0, 0, True)]
P[3][1] = [(0, 0, 0, True)]
P[3][2] = [(0, 0, 0, True)]
P[3][3] = [(0, 0, 1, True)]


# Problem 1
def value_iteration(P, nS ,nA, beta=1.0, tol=1e-8, maxiter=3000):
    """Perform Value Iteration according to the Bellman optimality principle and iterative policy evaluation.

    Parameters:
        P (dict): The dictionary describing the Markov relationship
                (P[state][action] = [(prob, nextstate, reward, is_terminal)...]).
        nS (int): The number of states.
        nA (int): The number of actions.
        beta (float): The discount rate (between 0 and 1).
        tol (float): The stopping criteria for the value iteration.
        maxiter (int): The maximum number of iterations to run value iteration for

    Returns:
       V (ndarray): The array V approximating the true optimal value function.
       n (int): number of iterations
    """

    # intialize the V array
    V0 = np.zeros(nS)
    # iterate through maxiter
    for i in range(maxiter):
        # set new V array
        V1 = np.copy(V0)
        for s in range(nS):
            # initialize state action vector
            state_action_vector = np.zeros(nA)
            # use code from lab file to update the state and action
            for a in range(nA):
                for tuple_info in P[s][a]:
                    p, next_s, r, _ = tuple_info
                    #calculate the reward
                    state_action_vector[a] += (p * (r + beta * V0[next_s]))
            # max reward
            V1[s] = np.max(state_action_vector)
        # make sure Vs are within tolerance
        if np.linalg.norm((V0 - V1)) < tol:
                break
        # update V0
        V0 = np.copy(V1)

    return np.array(V1), i + 1



# Problem 2
def policy_improvement(P, nS, nA, V, beta=1.0):
    """Returns the deterministic policy array for a given array V of the value function according
    to the Policy Improvement theorem.

    Parameters:
        P (dict): The dictionary describing the Markov relationship
                (P[state][action] = [(prob, nextstate, reward, is_terminal)...]).
        nS (int): The number of states.
        nA (int): The number of actions.
        V (ndarray): The array V approximating the true value function.
        beta (float): The discount rate (between 0 and 1).

    Returns:
        policy (ndarray): the deterministic mapping giving an action for a given state
    """
    # initialize the policy vector
    pi = np.zeros(nS)
    for s in range(nS):
        # initialize reward vecotr
        reward = np.zeros(nA)
        for a in range(nA):
            for tuple_info in P[s][a]:
                # update states using given code from problem 1
                p, next_s, r, _ = tuple_info
                #calculate the results of moving states
                reward[a] += (p * (r + beta * V[next_s]))
        # set s to the action with highest reward
        pi[s] = np.argmax(reward)
    return pi



# Problem 3
def iter_policy_eval(P, nS, nA, policy, beta=1.0, tol=1e-8):
    """Computes the value function for a given deterministic policy using iterative policy evaluation.

    Parameters:
        P (dict): The dictionary describing the Markov relationship
                (P[state][action] = [(prob, nextstate, reward, is_terminal)...]).
        nS (int): The number of states.
        nA (int): The number of actions.
        policy (ndarray): The deterministic policy to estimate the value function.
        beta (float): The discount rate (between 0 and 1).
        tol (float): The stopping criteria for the iterative value iteration.

    Returns:
        V (ndarray): The array V approximating the true value function.
    """
    # set go to true
    go = True
    # set V0
    V0 = np.zeros(nS)
    while go is True:
        # initialize V1
        V1 = np.zeros(nS)
        # go through all the states
        for s in range(nS):
            for tuple_info in P[s][policy[s]]:
                p, next_s, r, _ = tuple_info
                #calculate the reward
                V1[s] += (p * (r + beta * V0[next_s]))
        # stop iterating if we are within the tolerance
        if np.linalg.norm((V1 - V0)) < tol:
            break
        # update V0
        V0 = np.copy(V1)
    return V1



# Problem 4
def policy_iteration(P, nS, nA, beta=1.0, tol=1e-8, maxiter=200):
    """Perform Policy Iteration using the principles of policy evaluation and policy improvement.

    Parameters:
        P (dict): The dictionary describing the Markov relationship
                (P[state][action] = [(prob, nextstate, reward, is_terminal)...]).
        nS (int): The number of states.
        nA (int): The number of actions.
        beta (float): The discount rate (between 0 and 1).
        tol (float): The stopping criteria for the value iteration.
        maxiter (int): The maximum number of iterations to run policy iteration for

    Returns:
    	V (ndarray): An array V approximating the true optimal value function.
        policy (ndarray): An array representing the optimal deterministic policy
        n (int): number of iterations that were needed for policy iteration to converge
    """
    # initialize V0
    V = np.zeros(nS)
    # initialize the random policy vector
    pi_rand = np.random.choice(nA, nS)
    # iterate through range
    for i in range(maxiter):
        # set initial V using the policy evaluation function
        V = iter_policy_eval(P, nS, nA, pi_rand, beta, tol)
        # set the next policy array using the policy improvement function
        pi_next = policy_improvement(P, nS, nA, V, beta)
        # check if we are within the tolerance
        if np.linalg.norm((pi_next - pi_rand)) < tol:
            break
        # update the policy array
        pi_rand = pi_next
    return V, pi_next, i


# Problem 5 and 6
def frozen_lake(basic_case=True, M=1000, render=False):
    """ Finds the optimal deterministic policy to solve the FrozenLake problem using both
    policy and value iteration. It then computes an average of the discounted reward sum
    for M episodes. The function also renders the environment if stated.

    Parameters:
        basic_case (boolean): True for 4x4 and False for 8x8 environments.
        M (int): The number of episodes of FrozenLake-v1 to run.
        render (boolean): Whether to draw the environment.

    Returns (6 items):
        vi_value_func (ndarray): the optimal value function as given by value iteration
        vi_policy (ndarray): The optimal deterministic policy as given by value iteration.
        vi_avg_disct_rewards (float): The mean of the discounted rewards for M episodes of FrozenLake-v1
                                      using the policy from value iteration
        pi_value_func (ndarray): The optimal value function for the optimal policy from policy iteration.
        pi_policy (ndarray): The optimal deterministic policy as given by policy iteration.
        pi_avg_disct_rewards (float): The mean of the discounted rewards for M episodes of FrozenLake-v1
                                      using the policy from policy iteration.
    """
    # check if basic case is true
    if basic_case is True:
        envname = 'FrozenLake-v1'
        env = gym.make(envname).env
        env = env.unwrapped
        # find the number of states and actions
        states_n = env.observation_space.n
        actions_n = env.action_space.n
        dict_p = env.P
    else:
        envname = 'FrozenLake8x8-v1'
        env = gym.make(envname).env
        env = env.unwrapped
        # find the number of states and actions
        states_n = env.observation_space.n
        actions_n = env.action_space.n
        dict_p = env.P
    # initialize counts for rewards for policy and value iteration
    r_vi = 0
    r_pi = 0
    # use the value iteration function
    vi_val, vi_iters = value_iteration(dict_p, states_n, actions_n, beta=1.0, tol=1e-8, maxiter=3000)
    # find the optimal policy using our function
    vi_policy = policy_improvement(dict_p, states_n, actions_n, vi_val, beta=1.0)
    for m in range(M):
        # run the simulation
        virew = run_simulation(envname, vi_policy, render)
        # update the rewards
        r_vi += virew
    # divide by m
    vi_reward = r_vi / M
    # find optimal policy using policy iteration
    pi_val, pi_policy, _ = policy_iteration(dict_p, states_n, actions_n, beta=1.0, tol=1e-8, maxiter=200)
    for m in range(M):
        pirew = run_simulation(envname, pi_policy, render)
        r_pi += pirew
    # divide by M
    pi_reward = r_pi / M
    # close the enviornment
    env.close()
    return vi_policy, vi_reward, pi_val, pi_policy, pi_reward



# Problem 6
def run_simulation(env, policy, render=False, beta=1.0):
    """ Evaluates a deterministic policy by using it to run a simulation and calculating the total discounted
    reward sum obtained for one episode of the given environment.

    Parameters:
        env (gym environment): The gym environment.
        policy (ndarray): The deterministic policy used to take actions.
        beta (float): The discount factor.

    Returns:
        tot_disct_reward (float): the total discounted reward sum for one episode using the given policy.
    """
    #initialize the enviornment
    envname = env
    done = False
    truncated = False
    env = gym.make(envname, render_mode='human').env
    # set the env to t=0
    obs, info = env.reset()
    # start counts
    reward = 0
    k = 0
    # continue until simulation ends
    while not done and not truncated:
        # take the step that the policy says to
        action = int(policy[obs])
        obs, rew, done, truncated, info = env.step(action)
        # render if needed
        if render is True:
            env.render()
        # update reward and count
        reward += (beta**k) * rew
        k += 1
    return reward


# Problem 7
def model_comparison(episodes=1000):
    """ Compare Q-learning to value iteration by creating policies to solve the FrozenLake
    environment using the 8x8 grid and is_slippery=True.

    Parameters:
        episodes (int): the number of episodes to run FrozenLake-v1 for

    Returns (8 values):
        avg_Q_reward (float): the average discounted total reward of Q-learning
        avg_val_iter_reward (float): the average discounted total reward of value iteration
        statement (str): a string of 2-4 sentences that compares the differences between model-based
                         and model-free methods, specifically Q-learning vs. value iteration
    """
    raise NotImplementedError("Problem 7 Incomplete")


# if __name__ == "__main__":
    # print(value_iteration(P, 4, 4))
    # V = value_iteration(P, 4, 4)[0]
    # print(policy_improvement(P, 4, 4, V, beta=1.0))
    # policy = policy_improvement(P, 4, 4, V, beta=1.0)
    # print(iter_policy_eval(P, 4, 4, policy))
    # print(policy_iteration(P, 4, 4))

    # policy = frozen_lake()[0]
    # print(run_simulation('FrozenLake-v1', policy, render=True))