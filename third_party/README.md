# Third-party backbones

BACI operates on pretrained actor-flow pairs. This release does not vendor the two backbone repositories; `scripts/fetch_upstreams.sh` downloads their public implementations into this directory.

## Guided Flow Policy (GFP)

Public implementation:
https://github.com/Simple-Robotics/guided-flow-policy

## Flow Actor-Critic (FAC)

Public implementation:
https://github.com/JongseongChae/FAC

The upstream repositories retain their own licenses and attribution. BACI only adds the decision-critic refinement and selection rule in the top-level `baci/` package.
