# Notes

0 - Sedentary agent.

27 - Trained for 14k frames; dedicated sedentary agent.

28 - Increased the number of MCTS searches from 10 to 50. Seeing exploration in moves. Despite, still appear to converge towards sedentary life.

29 - Episode buffer cleared after every training section.
   
> The target reward becomes 0 because the maximum reward the agent has ever experienced was 0. Therefore it keeps striving for maintaining a reward of zero - learns to stay still. 

    - Remedy: collect many episodes of experience until random rewards are accidentally obtained, and only then start to train on those instances. In addition, keep episode steps higher, to allow more possible scenarios to unfold. Maybe use prioritized sampling to focus on moments with surprise (although, the initial untrained networks could mistakenly assign value estimates, leading to the prioritization of wrong moments(?)).