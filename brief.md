# Crossplay pilot

Determine whether two independently trained teams can exchange either member. Each episode has K independent requests. Only one binary reward, all correct, is returned after the last action. Each request has a separate message of L symbols, each in {0,1,2}. Indexing starts at zero. Planner and executor cannot inspect the other's observation or state.

* schedule. Book one of three slots. Planner knows one blocked slot x, executor knows a different blocked slot y. Choose the only feasible slot.
* circuit. Replace a broken selector setting on a simulated three-wire board to restore one lit lamp x known to the planner. Executor sees a permutation y with y[i] giving the lamp reached by selecting input i. Choose the required input.

All legal observation pairs are uniform. Test every pair. Before training, require unique solutions from an independent checker, self-play 1 under two fixed conventions, raw cross-play at most .5, translated 1, and solo ceilings at most .5. A local training pilot should yield high self-play and at least two distinct learned protocols recoverable by translation before expanding. Keep local CPU runs small, no paid services. Compare matched architecture ES arms, PG and controls. Seal policies before assessing unseen partners. Report failures, uncertainty, costs and limits.
