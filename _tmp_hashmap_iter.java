import java.io.*;
import java.util.*;

public class _tmp_hashmap_iter {
  public static void main(String[] args) throws Exception {
    HashMap<String, Integer> m = new HashMap<>();
    BufferedReader br = new BufferedReader(new InputStreamReader(System.in, "UTF-8"));
    String line;
    int i = 0;
    while ((line = br.readLine()) != null) {
      line = line.trim();
      if (line.isEmpty()) continue;
      m.put(line, i++);
    }
    for (Map.Entry<String, Integer> e : m.entrySet()) {
      System.out.println(e.getKey());
    }
  }
}
