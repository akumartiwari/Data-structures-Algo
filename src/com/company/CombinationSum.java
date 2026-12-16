package com.company;

import java.util.*;
import java.util.stream.Collectors;

class CombinationSum {
    // TC = O(2^n), SC = O(2^n)
    // Problem: Return combinations summing to target, reusing each candidate any number of times.
    // Algorithm: Sort candidates and backtrack from the current index, pruning sums above target.
    // Example: Input candidates=[2,3],target=5; Output [[2,3]]; Explanation: 2+3 reaches the target.
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> ans = new ArrayList<>();
        bfs(new ArrayList<>(), 0, 0, ans, target, candidates);
        return ans;
    }

    private void bfs(List<Integer> num, int sum, int index, List<List<Integer>> ans, int k, int[] candidates) {
        // base case
        if (sum == k) {
            ans.add(new ArrayList<>(num));
        } else if (sum > k) {
            return;
        } else {
            // For all position place numbers
            for (int p = index; p < candidates.length; p++) {
                num.add(candidates[p]);
                sum += candidates[p];
                bfs(num, sum, p, ans, k, candidates);
                num.remove(new Integer(candidates[p]));
                sum -= candidates[p];
            }
        }
    }

    // Problem: Return unique combinations summing to target, using each candidate at most once.
    // Algorithm: Backtrack with increasing indices and deduplicate completed combinations with a set.
    // Example: Input candidates=[1,1,2],target=3; Output [[1,2]]; Explanation: each selected value is used once.
    public List<List<Integer>> combinationSum2(int[] candidates, int target) {
        // Arrays.sort(candidates);
        Set<List<Integer>> ans = new HashSet<>();
        bfs(new ArrayList<>(), 0, 0, ans, target, candidates);
        return new ArrayList<>(ans);
    }

    private void bfs(List<Integer> num, int sum, int index, Set<List<Integer>> ans, int k, int[] candidates) {
        // base case
        if (sum == k) {
            Collections.sort(num);
            ans.add(new ArrayList<>(num));
        } else if (sum > k) {
            return;
        } else {
            // For all position place numbers
            for (int p = index; p < candidates.length; p++) {
                num.add(candidates[p]);
                sum += candidates[p];
                bfs(num, sum, p + 1, ans, k, candidates);
                num.remove(new Integer(candidates[p]));
                sum -= candidates[p];
            }
        }

    }
}
