package com.company;

import java.util.Collections;
import java.util.Map;
import java.util.TreeMap;

public class ATM {
    Map<Integer, Long> notes;

    public ATM() {
        notes = new TreeMap<>();
        notes.put(20, 0L);
        notes.put(50, 0L);
        notes.put(100, 0L);
        notes.put(200, 0L);
        notes.put(500, 0L);
    }

    // Problem: Add the supplied counts of each denomination to the ATM.
    // Algorithm: Traverse denominations in ascending order and accumulate their counts.
    // Example: Input counts=[1,0,0,0,0]; Output one 20-unit note available; Explanation: the first count adds one note.
    public void deposit(int[] banknotesCount) {
        int idx = 0;
        for (Map.Entry<Integer, Long> entry : notes.entrySet()) {
            notes.put(entry.getKey(), entry.getValue() + banknotesCount[idx++]);
        }
    }

    // Problem: Withdraw an amount using the available banknotes, or report failure.
    // Algorithm: Greedily try largest denominations first and commit counts only if the amount is exact.
    // Example: Input amount=20 with one 20-unit note; Output [1,0,0,0,0]; Explanation: the exact amount uses that note.
    public int[] withdraw(int amount) {
        int[] ans = new int[5];
        int idx = 4;
        // Use reverseOrder() method in the constructor
        TreeMap<Integer, Long> treeMap = new TreeMap<>(Collections.reverseOrder());
        treeMap.putAll(notes);
        for (Map.Entry<Integer, Long> entry : treeMap.entrySet()) {
            if (amount > 0) {
                int key = entry.getKey();
                long value = entry.getValue();
                long cnt = Math.min(amount / key, value);
                amount -= (int) (key * cnt);
                ans[idx--] = (int) cnt;
            } else break;
        }

        if (amount == 0) {
            int i = 0;
            for (Map.Entry<Integer, Long> entry : notes.entrySet()) {
                notes.put(entry.getKey(), entry.getValue() - ans[i++]);
            }
            return ans;
        }
        return new int[]{-1};
    }
}

/**
 * Your ATM object will be instantiated and called as such:
 * ATM obj = new ATM();
 * obj.deposit(banknotesCount);
 * int[] param_2 = obj.withdraw(amount);
 */
