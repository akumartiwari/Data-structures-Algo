package com.company;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.util.HashMap;import java.util.*;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class Main {
    /*These are one of the fast methods of reading input and writing output*/
    public static void main(String[] args) {

        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        PrintWriter out = new PrintWriter(System.out, true);
        {
            try {
                int t = Integer.parseInt(br.readLine());
                while (t-- > 0) {
                    String firstLine = br.readLine();
                    int n = Integer.parseInt(firstLine.split(" ")[0]);
                    int k = Integer.parseInt(firstLine.split(" ")[1]);



                    /*If you want to read numbers on the same line use StringTokenizer*/
                    StringTokenizer st = new StringTokenizer(br.readLine());
                    Integer[] arr = new Integer[n];

                    for (int i = 0; i < n; ++i) {
                        arr[i] = Integer.parseInt(st.nextToken());
                    }


                    // function to execute logic
                    minimumPossibleScore(arr, 0, k);
                }


            } catch (IOException e) {
                e.printStackTrace();
            }
        }

    }

    // Handle the case for duplicates in array
    // Problem: Compute the score for the array using up to k paired removals.
    // Algorithm: Sort, add floorDiv(min,max) for each removed extreme pair, then add all remaining values.
    // Example: Input arr=[1,2,3,4],score=0,k=1; Output prints 5; Explanation: floorDiv(1,4)=0 and 2+3 remain.
    private static void minimumPossibleScore(Integer[] arr, int score, int k) {
        // Math.floor(ai/aj) to your score, where ⌊xy⌋ is the maximum integer not exceeding xy.
        Arrays.sort(arr);
        List<Integer> arrlist = new ArrayList<Integer>();

        Collections.addAll(arrlist, arr);
        while (arrlist.size() > 0 && k-- > 0) {
            int num = arrlist.get(0);
            int den = arrlist.get(arrlist.size() - 1);
            score += Math.floorDiv(num, den);
            arrlist.remove(0);
            arrlist.remove(arrlist.size() - 1);
        }
        // Add remaining elements of array as it is:-
        for (Integer elem : arrlist) {
            score += elem;
        }

        System.out.println(score);
    }


    // Problem: Return a user's average body temperature across all medical-record API pages.
    // Algorithm: Fetch each page, extract temperatures, and format their arithmetic mean to one decimal place.
    // Example: Input temperatures=[36.5,37.5]; Output "37.0"; Explanation: their mean is 37.0.
    public static String getAverageTemperatureForUser(int userId) throws IOException {
        Pattern totalPagesPattern =
                Pattern.compile("\"total_pages\"\\s*:\\s*(\\d+)");
        Pattern temperaturePattern =
                Pattern.compile("\"bodyTemperature\"\\s*:\\s*(-?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?)");

        double sum = 0.0;
        int recordCount = 0;
        int totalPages = 1;

        for (int page = 1; page <= totalPages; page++) {
            String endpoint = "https://jsonmock.hackerrank.com/api/medical_records"
                    + "?userId=" + userId + "&page=" + page;

            HttpURLConnection connection =
                    (HttpURLConnection) new URL(endpoint).openConnection();
            connection.setRequestMethod("GET");
            connection.setRequestProperty("Accept", "application/json");

            StringBuilder response = new StringBuilder();
            try {
                int status = connection.getResponseCode();
                if (status != HttpURLConnection.HTTP_OK) {
                    throw new IOException("API request failed with HTTP status " + status);
                }

                try (BufferedReader reader = new BufferedReader(
                        new InputStreamReader(connection.getInputStream(), StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        response.append(line);
                    }
                }
            } finally {
                connection.disconnect();
            }

            String json = response.toString();

            if (page == 1) {
                Matcher pagesMatcher = totalPagesPattern.matcher(json);
                if (!pagesMatcher.find()) {
                    throw new IOException("API response is missing total_pages");
                }
                totalPages = Integer.parseInt(pagesMatcher.group(1));
            }

            Matcher temperatureMatcher = temperaturePattern.matcher(json);
            while (temperatureMatcher.find()) {
                sum += Double.parseDouble(temperatureMatcher.group(1));
                recordCount++;
            }
        }

        if (recordCount == 0) {
            return "0";
        }

        return String.format(Locale.US, "%.1f", sum / recordCount);
    }
}
