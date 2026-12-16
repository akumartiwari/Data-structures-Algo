package com.company;

import java.util.HashMap;import java.util.*;

public class ObjectOrientedDesign {
    //Author: Anand
    class TextEditor {

        int cursorPos;
        StringBuilder sb;

        public TextEditor() {
            cursorPos = 0;
            sb = new StringBuilder();
        }

        // Problem: Insert text at the editor's current cursor position.
        // Algorithm: Insert into the StringBuilder and advance the cursor by the inserted length.
        // Example: Input empty editor,addText("abc"); Output text="abc",cursor=3; Explanation: insertion advances the cursor by three.
        public void addText(String text) {
            sb.insert(cursorPos, text);
            cursorPos += text.length();
        }

        // Problem: Delete up to k characters immediately before the cursor.
        // Algorithm: Remove the available prefix segment and return its length.
        // Example: Input text="abc",cursor=3,k=1; Output 1; Explanation: the final character is removed, leaving "ab".
        public int deleteText(int k) {
            int min = Math.min(k, cursorPos);
            cursorPos -= min;
            sb.delete(cursorPos, cursorPos + min);
            return min;
        }

        // Problem: Move the cursor left by up to k positions and show up to ten preceding characters.
        // Algorithm: Clamp the cursor at zero and return the substring ending at its new position.
        // Example: Input text="abcdef",cursor=6,k=2; Output "abcd"; Explanation: the cursor moves to index 4.
        public String cursorLeft(int k) {
            int min = Math.min(k, cursorPos);
            cursorPos -= min;
            return cursorPos < 10 ? sb.substring(0, cursorPos) : sb.substring(cursorPos - 10, cursorPos);
        }

        // Problem: Move the cursor right by up to k positions and show up to ten preceding characters.
        // Algorithm: Clamp the cursor at the text length and return the substring ending at its new position.
        // Example: Input text="abcdef",cursor=2,k=2; Output "abcd"; Explanation: the cursor moves to index 4.
        public String cursorRight(int k) {
            cursorPos = Math.min(sb.length(), cursorPos + k);
            return cursorPos < 10 ? sb.substring(0, cursorPos) : sb.substring(cursorPos - 10, cursorPos);
        }
    }

    /**
     * Your TextEditor object will be instantiated and called as such:
     * TextEditor obj = new TextEditor();
     * obj.addText(text);
     * int param_2 = obj.deleteText(k);
     * String param_3 = obj.cursorLeft(k);
     * String param_4 = obj.cursorRight(k);
     */

    class LUPrefix {

        int n, l;
        TreeSet<Integer> set;

        public LUPrefix(int n) {
            this.n = n;
            l = 0;
            set = new TreeSet<>();
        }

        // Problem: Record an uploaded video and maintain the longest uploaded prefix.
        // Algorithm: Store the video number and advance the prefix while each next number is present.
        // Example: Input uploads 1 then 2; Output longest()=2; Explanation: both videos form a consecutive prefix.
        public void upload(int video) {
            set.add(video);
            if (video == 1 && l == 0) l = 1;
            int prev = l;
            while (set.contains(++prev)) {
            }
            l = --prev;
        }

        public int longest() {
            return l;
        }
    }

    /**
     * Your LUPrefix object will be instantiated and called as such:
     * LUPrefix obj = new LUPrefix(n);
     * obj.upload(video);
     * int param_2 = obj.longest();
     */


    class FindSumPairs {
        int[] nums1;
        int[] nums2;

        Map<Integer, Integer> map2;

        public FindSumPairs(int[] nums1, int[] nums2) {
            this.nums1 = nums1;
            this.nums2 = nums2;
            map2 = new HashMap<>();

            for (int num : nums2) map2.put(num, map2.getOrDefault(num, 0) + 1);
        }

        // Problem: Add val to nums2[index] while maintaining pair-sum counts.
        // Algorithm: Decrement the old value's frequency, update the element, and increment the new frequency.
        // Example: Input nums2=[1,2],index=0,val=1; Output nums2=[2,2]; Explanation: index 0 is incremented by 1.
        public void add(int index, int val) {
            map2.put(nums2[index], map2.getOrDefault(nums2[index], 0) - 1);
            if (map2.get(nums2[index]) <= 0) map2.remove(nums2[index]);
            nums2[index] += val;
            map2.put(nums2[index], map2.getOrDefault(nums2[index], 0) + 1);
        }

        // Problem: Count index pairs, one from each array, whose values sum to tot.
        // Algorithm: For each nums1 value, add the stored frequency of its complement in nums2.
        // Example: Input nums1=[1],nums2=[2,2],tot=3; Output 2; Explanation: both second-array values pair with 1.
        public int count(int tot) {
            int cnt = 0;
            for (int num : nums1) {
                if (map2.containsKey(tot - num))
                    cnt += map2.get(tot - num);
            }
            return cnt;
        }
    }

/**
 * Your FindSumPairs object will be instantiated and called as such:
 * FindSumPairs obj = new FindSumPairs(nums1, nums2);
 * obj.add(index,val);
 * int param_2 = obj.count(tot);
 */
}


class Allocator {

    int[] allocator;

    TreeMap<Integer, Integer> tm;

    public Allocator(int n) {
        allocator = new int[n];
        tm = new TreeMap<>();
        tm.put(0, n);
    }

    // Problem: Allocate the first contiguous free block of size elements to mID.
    // Algorithm: Scan ordered free-interval starts for a large enough span, then mark the selected cells.
    // Example: Input n=5,size=2,mID=7; Output start index 0; Explanation: the first two cells are free.
    public int allocate(int size, int mID) {
        int ind = -1;
        for (Map.Entry<Integer, Integer> entry : tm.entrySet()) {
            if ((entry.getValue() - entry.getKey()) >= size) {
                ind = entry.getKey();
                break;
            }
        }

        if (ind != -1) {

            // place the next freed index
            int ni = ind + size;

            if (tm.ceilingKey(ni) == null) {
                tm.put(ni, allocator.length);
            }

            if (ind != -1 && tm.get(ind) > ni) {
                tm.put(ni, tm.get(ind));
            }

            tm.remove(ind);

            // maintain allocator
            for (int i = ind; i < ind + size; i++) {
                allocator[i] = mID;
            }
        }
        System.out.println(tm);
        return ind;
    }

    // Problem: Free every allocated cell owned by mID and return the number released.
    // Algorithm: Incomplete: clears matching cells, then merges intervals while mutating the map being traversed.
    // Example: Input n=10; allocate(2,7),allocate(2,8),allocate(2,9),free(7),free(8); Output ConcurrentModificationException; Explanation: interval merging mutates the iterated map.
    public int free(int mID) {
        int cnt = 0;
        System.out.println(Arrays.toString(allocator) + "size=" + allocator.length);
        int i = 0;
        while (i < allocator.length) {
            int ind = i;
            while (ind < allocator.length && allocator[ind] == mID) {
                allocator[ind] = 0;
                ind++;
                cnt++;
            }

            // maintain map
            if (ind > i) tm.put(i, ind);
            i = ind + 1;
        }

        Set<Integer> remove = new HashSet<>();
        //Map Merge operation
        int prevK = -1, prevV = -1;
        for (Map.Entry<Integer, Integer> entry : tm.entrySet()) {

            if (entry.getKey() == entry.getValue()) remove.add(entry.getKey());
            if (prevV == entry.getKey()) {
                tm.remove(prevK);
                tm.put(prevK, entry.getValue());
            }

            prevV = entry.getValue();
            prevK = entry.getKey();
        }
        for (int r : remove) tm.remove(r);
        System.out.println(tm);

        return cnt;
    }


    class DataStream {

        boolean lastKInt;
        int cntK;

        int value;
        int k;

        public DataStream(int value, int k) {
            cntK = 0;
            this.value = value;
            this.k = k;
        }

        // Problem: Report whether the latest k stream values all equal the configured value.
        // Algorithm: Increment the matching-run count or reset it, then compare it with k.
        // Example: Input value=4,k=3,stream=[4,4,4]; Output false,false,true; Explanation: the matching run reaches length three on the last call.
        public boolean consec(int num) {

            if (num == value) cntK++;

            else {
                cntK = 0;
            }

            return cntK >= k;
        }
    }

/**
 * Your DataStream object will be instantiated and called as such:
 * DataStream obj = new DataStream(value, k);
 * boolean param_1 = obj.consec(num);
 */
}
/**
 * Your Allocator object will be instantiated and called as such:
 * Allocator obj = new Allocator(n);
 * int param_1 = obj.allocate(size,mID);
 * int param_2 = obj.free(mID);
 */
