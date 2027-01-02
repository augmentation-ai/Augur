module kv_codec

fn tern(x: Int,scale: Int) -> Int effect[Pure]
  if x > scale / 2
    2
  else
    if x < 0 - scale / 2
      0
    else
      1
    end
  end
end

fn q2(x: Int,step: Int) -> Int effect[Pure]
  if x < 0 - 2 * step
    0
  else
    if x < 0
      1
    else
      if x < 2 * step
        2
      else
        3
      end
    end
  end
end

fn decode2(code: Int,step: Int) -> Int effect[Pure]
  (2 * code - 3) * step
end

fn corrected(sum: Int,a: Int,b: Int,alpha: Int) -> Int effect[Pure]
  sum + alpha * a * b
end

fn had16(x0: Int,x1: Int,x2: Int,x3: Int,x4: Int,x5: Int,x6: Int,x7: Int,x8: Int,x9: Int,x10: Int,x11: Int,x12: Int,x13: Int,x14: Int,x15: Int,idx: Int) -> Int effect[Pure]
  let b1_0 = x0 + x1
  let b1_1 = x0 - x1
  let b1_2 = x2 + x3
  let b1_3 = x2 - x3
  let b1_4 = x4 + x5
  let b1_5 = x4 - x5
  let b1_6 = x6 + x7
  let b1_7 = x6 - x7
  let b1_8 = x8 + x9
  let b1_9 = x8 - x9
  let b1_10 = x10 + x11
  let b1_11 = x10 - x11
  let b1_12 = x12 + x13
  let b1_13 = x12 - x13
  let b1_14 = x14 + x15
  let b1_15 = x14 - x15
  let b2_0 = b1_0 + b1_2
  let b2_1 = b1_1 + b1_3
  let b2_2 = b1_0 - b1_2
  let b2_3 = b1_1 - b1_3
  let b2_4 = b1_4 + b1_6
  let b2_5 = b1_5 + b1_7
  let b2_6 = b1_4 - b1_6
  let b2_7 = b1_5 - b1_7
  let b2_8 = b1_8 + b1_10
  let b2_9 = b1_9 + b1_11
  let b2_10 = b1_8 - b1_10
  let b2_11 = b1_9 - b1_11
  let b2_12 = b1_12 + b1_14
  let b2_13 = b1_13 + b1_15
  let b2_14 = b1_12 - b1_14
  let b2_15 = b1_13 - b1_15
  let b4_0 = b2_0 + b2_4
  let b4_1 = b2_1 + b2_5
  let b4_2 = b2_2 + b2_6
  let b4_3 = b2_3 + b2_7
  let b4_4 = b2_0 - b2_4
  let b4_5 = b2_1 - b2_5
  let b4_6 = b2_2 - b2_6
  let b4_7 = b2_3 - b2_7
  let b4_8 = b2_8 + b2_12
  let b4_9 = b2_9 + b2_13
  let b4_10 = b2_10 + b2_14
  let b4_11 = b2_11 + b2_15
  let b4_12 = b2_8 - b2_12
  let b4_13 = b2_9 - b2_13
  let b4_14 = b2_10 - b2_14
  let b4_15 = b2_11 - b2_15
  let b8_0 = b4_0 + b4_8
  let b8_1 = b4_1 + b4_9
  let b8_2 = b4_2 + b4_10
  let b8_3 = b4_3 + b4_11
  let b8_4 = b4_4 + b4_12
  let b8_5 = b4_5 + b4_13
  let b8_6 = b4_6 + b4_14
  let b8_7 = b4_7 + b4_15
  let b8_8 = b4_0 - b4_8
  let b8_9 = b4_1 - b4_9
  let b8_10 = b4_2 - b4_10
  let b8_11 = b4_3 - b4_11
  let b8_12 = b4_4 - b4_12
  let b8_13 = b4_5 - b4_13
  let b8_14 = b4_6 - b4_14
  let b8_15 = b4_7 - b4_15
  if idx == 0
    b8_0
  else
    if idx == 1
      b8_1
    else
      if idx == 2
        b8_2
      else
        if idx == 3
          b8_3
        else
          if idx == 4
            b8_4
          else
            if idx == 5
              b8_5
            else
              if idx == 6
                b8_6
              else
                if idx == 7
                  b8_7
                else
                  if idx == 8
                    b8_8
                  else
                    if idx == 9
                      b8_9
                    else
                      if idx == 10
                        b8_10
                      else
                        if idx == 11
                          b8_11
                        else
                          if idx == 12
                            b8_12
                          else
                            if idx == 13
                              b8_13
                            else
                              if idx == 14
                                b8_14
                              else
                                b8_15
                              end
                            end
                          end
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
end

fn dot2(word: Int,x0: Int,x1: Int,x2: Int,x3: Int,x4: Int,x5: Int,x6: Int,x7: Int,x8: Int,x9: Int,x10: Int,x11: Int,x12: Int,x13: Int,x14: Int,x15: Int) -> Int effect[Pure]
  (word / 1 % 4 * 2 - 3) * x0 + (word / 4 % 4 * 2 - 3) * x1 + (word / 16 % 4 * 2 - 3) * x2 + (word / 64 % 4 * 2 - 3) * x3 + (word / 256 % 4 * 2 - 3) * x4 + (word / 1024 % 4 * 2 - 3) * x5 + (word / 4096 % 4 * 2 - 3) * x6 + (word / 16384 % 4 * 2 - 3) * x7 + (word / 65536 % 4 * 2 - 3) * x8 + (word / 262144 % 4 * 2 - 3) * x9 + (word / 1048576 % 4 * 2 - 3) * x10 + (word / 4194304 % 4 * 2 - 3) * x11 + (word / 16777216 % 4 * 2 - 3) * x12 + (word / 67108864 % 4 * 2 - 3) * x13 + (word / 268435456 % 4 * 2 - 3) * x14 + (word / 1073741824 % 4 * 2 - 3) * x15
end

