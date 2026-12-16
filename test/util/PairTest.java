package util;

import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

public class PairTest {
    public static void main(String[] args) {
        Pair<Integer, String> pair = new Pair<>(1, "one");
        Pair<Integer, String> equal = new Pair<>(1, "one");
        Pair<Integer, String> different = new Pair<>(1, "two");

        check(pair.getKey() == 1 && "one".equals(pair.getValue()), "accessors");
        check(pair.equals(equal) && equal.equals(pair), "value equality");
        check(pair.hashCode() == equal.hashCode(), "equal hash codes");
        check(!pair.equals(different) && !pair.equals(null) && !pair.equals("1=one"), "inequality");
        check("1=one".equals(pair.toString()), "string representation");

        Map<Pair<Integer, String>, Integer> map = new HashMap<>();
        map.put(pair, 42);
        check(Integer.valueOf(42).equals(map.get(equal)), "map lookup");
        Set<Pair<Integer, String>> set = new HashSet<>();
        set.add(pair);
        check(set.contains(equal), "set lookup");

        Pair<String, String> nullPair = new Pair<>(null, null);
        check(nullPair.equals(new Pair<String, String>(null, null)), "null equality");
        check(nullPair.hashCode() == new Pair<String, String>(null, null).hashCode(), "null hash code");
        check("null=null".equals(nullPair.toString()), "null string representation");
    }

    private static void check(boolean condition, String description) {
        if (!condition) throw new AssertionError(description);
    }
}
