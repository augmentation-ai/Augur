module hadamard

fn fwht(x: List[Int]) -> List[Int] effect[Pure]
  let b1 = [x[0] + x[1], x[0] - x[1], x[2] + x[3], x[2] - x[3], x[4] + x[5], x[4] - x[5], x[6] + x[7], x[6] - x[7], x[8] + x[9], x[8] - x[9], x[10] + x[11], x[10] - x[11], x[12] + x[13], x[12] - x[13], x[14] + x[15], x[14] - x[15]]
  let b2 = [b1[0] + b1[2], b1[1] + b1[3], b1[0] - b1[2], b1[1] - b1[3], b1[4] + b1[6], b1[5] + b1[7], b1[4] - b1[6], b1[5] - b1[7], b1[8] + b1[10], b1[9] + b1[11], b1[8] - b1[10], b1[9] - b1[11], b1[12] + b1[14], b1[13] + b1[15], b1[12] - b1[14], b1[13] - b1[15]]
  let b4 = [b2[0] + b2[4], b2[1] + b2[5], b2[2] + b2[6], b2[3] + b2[7], b2[0] - b2[4], b2[1] - b2[5], b2[2] - b2[6], b2[3] - b2[7], b2[8] + b2[12], b2[9] + b2[13], b2[10] + b2[14], b2[11] + b2[15], b2[8] - b2[12], b2[9] - b2[13], b2[10] - b2[14], b2[11] - b2[15]]
  let b8 = [b4[0] + b4[8], b4[1] + b4[9], b4[2] + b4[10], b4[3] + b4[11], b4[4] + b4[12], b4[5] + b4[13], b4[6] + b4[14], b4[7] + b4[15], b4[0] - b4[8], b4[1] - b4[9], b4[2] - b4[10], b4[3] - b4[11], b4[4] - b4[12], b4[5] - b4[13], b4[6] - b4[14], b4[7] - b4[15]]
  return b8
end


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

fn next(seed: Int) -> Int effect[Pure]
  return seed * 48271 % 2147483647
end
fn absolute(x: Int) -> Int effect[Pure]
  if x < 0
    return 0 - x
  end
  return x
end
fn root(x: Float) -> Float effect[Pure]
  if x == 0.0
    return 0.0
  end
  let mut v = x
  let mut i = 0
  while i < 80
    v = (v + x / v) / 2.0
    i = i + 1
  end
  return v
end
fn draws(seed: Int, span: Int) -> List[Int] effect[Pure]
  let mut rng = seed
  let mut v: List[Int] = []
  let mut i = 0
  while i < 16
    rng = next(rng)
    v = list_push(v,rng % (span * 2 + 1) - span)
    i = i + 1
  end
  return v
end
fn sign(seed: Int) -> Int effect[Pure]
  return 1 - 2 * (seed % 2)
end
fn block_score(row: Int, sample: Int, block: Int, mode: Int, dense: Int) -> Int effect[Pure]
  let u = next(7919 + row * 200 + block)
  let wr = next(u * u % 2147483647)
  let v = next(567011 + sample * 200 + block)
  let xr = next(v * v % 2147483647)
  let mut w = fwht(draws(wr,1))
  if dense == 1
    w = draws(wr,5)
  end
  let x = draws(xr,2)
  let mut spike = 0
  let mut boost = 0
  let mut rank = 0
  if mode == 3
    rank = 8
  end
  if mode == 4
    rank = 16
  end
  if block % 12 == 0 && block / 12 < 16
    spike = sign(wr) * 3 * (10 + next(wr) % 21)
    boost = sign(xr) * (10 + next(xr) % 21)
  end
  let mut delta = spike
  if block / 12 < rank
    delta = 0
  end
  let mut wa: List[Int] = []
  let mut xa: List[Int] = []
  let mut j = 0
  while j < 16
    let mut a = w[j]
    let mut b = x[j]
    if j == 0
      a = a + delta
      b = b + boost
    end
    if j == 7 && wr % 4 == 0
      a = a + 1
    end
    wa = list_push(wa,a)
    xa = list_push(xa,b)
    j = j + 1
  end
  if mode >= 2
    wa = fwht(wa)
    xa = fwht(xa)
  end
  let mut sum = 0
  let mut packed = 0
  j = 16
  while j > 0
    j = j - 1
    if mode == 0
      sum = sum + wa[j] * xa[j]
    else
      if mode == 1
        packed = packed * 3 + tern(wa[j],4)
      else
        packed = packed * 3 + tern(wa[j],16)
      end
    end
  end
  if mode != 0
    while j < 16
      let mut val = packed % 3 - 1
      packed = packed / 3
      if mode == 1
        val = val * 4
      end
      sum = sum + val * xa[j]
      j = j + 1
    end
  end
  return corrected(sum,spike - delta,x[0] + boost,1)
end
fn logit(row: Int,sample: Int,mode: Int,dense: Int) -> Int effect[Pure]
  let mut acc = 0
  let mut i = 0
  while i < 200
    acc = acc + block_score(row,sample,i,mode,dense)
    i = i + 1
  end
  return acc
end
fn metric(dense: Int,mode: Int) -> Int effect[Io]
  let mut aa = 0
  let mut bb = 0
  let mut ab = 0
  let mut err = 0
  let mut wins = 0
  let mut s = 0
  while s < 12
    let mut i = 0
    let mut best = -9999999
    let mut pred = -9999999
    let mut a = -1
    let mut b = -1
    while i < 256
      let y = logit(i,s,0,dense)
      let z = logit(i,s,mode,dense)
      if y > best
        best = y
        a = i
      end
      if z > pred
        pred = z
        b = i
      end
      aa = aa + y * y
      bb = bb + z * z
      ab = ab + y * z
      err = err + (y - z) * (y - z)
      i = i + 1
    end
    if a == b
      wins = wins + 1
    end
    s = s + 1
  end
  let cosine = int_to_float(ab) / root(int_to_float(aa) * int_to_float(bb))
  let rmse = root(int_to_float(err) / 3072.0)
  let label = str_concat(format_int(dense),str_concat(" mode=",format_int(mode)))
  let values = str_concat(" cosine_ppm=",str_concat(format_int(float_to_int(1000000.0 * cosine)),str_concat(" rmse_milli=",format_int(float_to_int(rmse * 1000.0)))))
  print_line(str_concat(label,str_concat(values,str_concat(" top1_of12=",format_int(wins)))))
  return wins
end
fn weights() -> Int effect[Io]
  let mut m = 1
  while m <= 4
    let _a = metric(0,m)
    let _b = metric(1,m)
    m = m + 1
  end
  return exit_code(0)
end
fn dot(a: List[Int],b: List[Int]) -> Int effect[Pure]
  let mut j = 0
  let mut z = 0
  while j < 16
    z = z + a[j] * b[j]
    j = j + 1
  end
  return z
end
fn key(h: Int,t: Int,a: List[Int],b: List[Int]) -> List[Int] effect[Pure]
  if t == 3077 + h
    return a
  end
  if t == 2221 + h
    return b
  end
  return draws(next(56533 + h * 8192 + t),2)
end
fn page(h: Int,t: Int,a: List[Int],b: List[Int]) -> List[Int] effect[Pure]
  let mut i = 0
  let mut out: List[Int] = []
  while i < 256
    let x = key(h,t + i,a,b)
    let mut j = 0
    while j < 16
      out = list_push(out,x[j])
      j = j + 1
    end
    i = i + 1
  end
  return out
end
fn fullscan(page_data: List[Int],q: List[Int]) -> Int effect[Pure]
  let mut i = 0
  let mut z = 0
  while i < 4096
    let score = q[0] * page_data[i + 0] + q[1] * page_data[i + 1] + q[2] * page_data[i + 2] + q[3] * page_data[i + 3] + q[4] * page_data[i + 4] + q[5] * page_data[i + 5] + q[6] * page_data[i + 6] + q[7] * page_data[i + 7] + q[8] * page_data[i + 8] + q[9] * page_data[i + 9] + q[10] * page_data[i + 10] + q[11] * page_data[i + 11] + q[12] * page_data[i + 12] + q[13] * page_data[i + 13] + q[14] * page_data[i + 14] + q[15] * page_data[i + 15]
    z = z + score * score
    i = i + 16
  end
  return z
end
fn calibration(head: Int,qa: List[Int],qb: List[Int]) -> List[Int] effect[Pure]
  let mut scales: List[Int] = []
  let mut j = 0
  while j < 16
    let mut t = 4
    let mut total = 0
    while t < 132
      let h = fwht(key(head,t,qa,qb))
      total = total + absolute(h[j])
      t = t + 1
    end
    scales = list_push(scales,1 + total / 192)
    j = j + 1
  end
  return scales
end
fn pack2(h: List[Int],scales: List[Int],v: Bool) -> Int effect[Pure]
  let mut j = 16
  let mut code = 0
  if v
    let mut norm = 0
    while j > 0
      j = j - 1
      norm = norm + absolute(h[j])
    end
    code = 1 + norm / 24
    j = 16
  end
  let step = code
  while j > 0
    j = j - 1
    let mut scale = scales[j]
    if v
      scale = step
    end
    code = code * 4 + q2(h[j],scale)
  end
  return code
end
fn score2(code: Int,query: List[Int],scales: List[Int]) -> Int effect[Pure]
  let mut word = code
  let mut j = 0
  let mut score = 0
  while j < 16
    score = score + query[j] * decode2(word % 4,scales[j])
    word = word / 4
    j = j + 1
  end
  return score
end
fn unpack_v(word: Int) -> List[Int] effect[Pure]
  let step = word / 4294967296
  let mut code = word
  let mut j = 0
  let mut h: List[Int] = []
  while j < 16
    h = list_push(h,decode2(code % 4,step))
    code = code / 4
    j = j + 1
  end
  return fwht(h)
end
fn find_hit(t: Int,ids: List[Int]) -> Int effect[Pure]
  let mut k = 0
  while k < len(ids)
    if t == ids[k]
      return k
    end
    k = k + 1
  end
  return -1
end
fn retained(head: Int,qa: List[Int],qb: List[Int]) -> List[Int] effect[Pure]
  let mut ids: List[Int] = [0,1,2,3]
  while len(ids) < 8
    let mut t = 4
    let mut best = -99999
    let mut index = -1
    while t < 4096
      let score = dot(qa,key(head,t,qa,qb))
      if score > best && find_hit(t,ids) < 0
        best = score
        index = t
      end
      t = t + 1
    end
    ids = list_push(ids,index)
  end
  return ids
end
fn exact(cache: List[Int],slot: Int,q: List[Int]) -> Int effect[Pure]
  let mut j = 0
  let mut z = 0
  while j < 16
    z = z + cache[slot * 32 + j] * q[j]
    j = j + 1
  end
  return z * 16
end
fn sweep(keys: List[Int],cache: List[Int],q: List[Int],rot: List[Int],scales: List[Int]) -> Int effect[Pure]
  let gains = scaled(rot,scales)
  let mut i = 0
  let mut checksum = 0
  while i < 4096
    let w = keys[i]
    let mut score = 0
    if w < 0
      score = exact(cache,0 - w - 1,q)
    else
      score = adjusted(w,fastdot(w,gains))
    end
    checksum = checksum + score * score
    i = i + 1
  end
  return checksum
end
fn bench(head: Int,qa: List[Int],qb: List[Int],keys: List[Int],cache: List[Int],scales: List[Int]) -> Int effect[Io]
  let part0 = page(head,0,qa,qb)
  let part1 = page(head,256,qa,qb)
  let part2 = page(head,512,qa,qb)
  let part3 = page(head,768,qa,qb)
  let part4 = page(head,1024,qa,qb)
  let part5 = page(head,1280,qa,qb)
  let part6 = page(head,1536,qa,qb)
  let part7 = page(head,1792,qa,qb)
  let part8 = page(head,2048,qa,qb)
  let part9 = page(head,2304,qa,qb)
  let part10 = page(head,2560,qa,qb)
  let part11 = page(head,2816,qa,qb)
  let part12 = page(head,3072,qa,qb)
  let part13 = page(head,3328,qa,qb)
  let part14 = page(head,3584,qa,qb)
  let part15 = page(head,3840,qa,qb)

  let mut raw = 0
  let mut packed = 0
  let mut raw_ns = 0
  let mut packed_ns = 0
  let mut n = 0
  while n < 128
    let query = draws(next(n + 23),2)
    let t = clock_monotonic_ns()
    raw = raw + fullscan(part0,query)
    raw = raw + fullscan(part1,query)
    raw = raw + fullscan(part2,query)
    raw = raw + fullscan(part3,query)
    raw = raw + fullscan(part4,query)
    raw = raw + fullscan(part5,query)
    raw = raw + fullscan(part6,query)
    raw = raw + fullscan(part7,query)
    raw = raw + fullscan(part8,query)
    raw = raw + fullscan(part9,query)
    raw = raw + fullscan(part10,query)
    raw = raw + fullscan(part11,query)
    raw = raw + fullscan(part12,query)
    raw = raw + fullscan(part13,query)
    raw = raw + fullscan(part14,query)
    raw = raw + fullscan(part15,query)

    let u = clock_monotonic_ns()
    packed = packed + sweep(keys,cache,query,fwht(query),scales)
    let v = clock_monotonic_ns()
    raw_ns = raw_ns + u - t
    packed_ns = packed_ns + v - u
    n = n + 1
  end
  print_line(str_concat("full_scan_ns=",format_int(raw_ns / 128)))
  print_line(str_concat("packed_scan_ns=",format_int(packed_ns / 128)))
  print_line(str_concat("check=",format_int(raw + packed)))
  return 0
end
fn kv_head(head: Int) -> Int effect[Io]
  let qa = fwht([1,1,-1,1,1,-1,1,1,-1,-1,1,-1,1,1,1,-1])
  let qb = fwht([1,-1,-1,-1,1,1,1,-1,-1,1,1,1,1,-1,1,1])
  let ids = retained(head,qa,qb)
  assert ids[4] == 3077 + head && find_hit(2221 + head,ids) < 0
  let scales = calibration(head,qa,qb)
  let mut cache: List[Int] = []
  let mut keys: List[Int] = []
  let mut values: List[Int] = []
  let mut t = 0
  while t < 8
    let k = key(head,ids[t],qa,qb)
    let v = draws(next(1777 + ids[t] + head * 5000),4)
    let mut j = 0
    while j < 32
      if j < 16
        cache = list_push(cache,k[j])
      else
        cache = list_push(cache,v[j - 16])
      end
      j = j + 1
    end
    t = t + 1
  end
  t = 0
  while t < 4096
    let slot = find_hit(t,ids)
    if slot >= 0
      keys = list_push(keys,0 - slot - 1)
      values = list_push(values,0 - slot - 1)
    else
      keys = list_push(keys,gainpack(fwht(key(head,t,qa,qb)),scales))
      values = list_push(values,pack2(fwht(draws(next(1777 + t + head * 5000),4)),scales,true))
    end
    t = t + 1
  end
  let bytes = 8 * (len(keys) + len(values) + len(cache) + len(ids) + len(scales))
  assert 5 * bytes < 4096 * 16 * 8
  print_line(str_concat("resident_payload_bytes=",format_int(bytes)))
  let mut test = 0
  while test < 2
    let mut query = qa
    if test == 1
      query = qb
    end
    let rot = fwht(query)
    let mut top = -999999
    let mut peak = -999999
    let mut best = -1
    let mut found = -1
    let mut err = 0
    let mut score_err = 0
    t = 0
    while t < 4096
      let raw = dot(query,key(head,t,qa,qb)) * 16
      let val = draws(next(1777 + t + head * 5000),4)
      let mut s = 0
      let mut j = 0
      if keys[t] < 0
        let slot = 0 - keys[t] - 1
        s = exact(cache,slot,query)
        assert s == raw && values[t] == keys[t]
        while j < 16
          assert val[j] == cache[slot * 32 + 16 + j]
          j = j + 1
        end
      else
        s = adjusted(keys[t],score2(keys[t],rot,scales))
        let v = unpack_v(values[t])
        while j < 16
          let dif = val[j] * 16 - v[j]
          err = err + dif * dif
          j = j + 1
        end
      end
      score_err = score_err + (s - raw) * (s - raw)
      if raw > top
        best = t
        top = raw
      end
      if s > peak
        found = t
        peak = s
      end
      t = t + 1
    end
    print_line(str_concat("reference_id=",str_concat(format_int(best),str_concat(" packed_id=",format_int(found)))))
    print_line(str_concat("peak_x16=",str_concat(format_int(top),str_concat(" packed_x16=",format_int(peak)))))
    print_line(str_concat("score_sse_x256=",str_concat(format_int(score_err),str_concat(" v_sse_x256=",format_int(err)))))
    assert best == found
    assert peak == top
    test = test + 1
  end
  let mut sum = 0
  let mut n = 0
  let mut elapsed = 0
  while n < 1024
    let q = scaled(fwht(draws(next(33 + n),3)),scales)
    let start = clock_monotonic_ns()
    let mut i = 0
    while i < 256
      let code = keys[i]
      if code >= 0
        sum = sum + adjusted(code,fastdot(code,q))
      end
      i = i + 1
    end
    elapsed = elapsed + clock_monotonic_ns() - start
    n = n + 1
  end
  print_line(str_concat("hot_tile_256_ns=",format_int(elapsed / 1024)))
  print_line(format_int(sum))
  return bench(head,qa,qb,keys,cache,scales)
end
fn kv() -> Int effect[Io]
  let _a = kv_head(0)
  let _b = kv_head(1)
  return exit_code(0)
end

fn scaled(q: List[Int],sc: List[Int]) -> List[Int] effect[Pure]
  return [q[0] * sc[0],q[1] * sc[1],q[2] * sc[2],q[3] * sc[3],q[4] * sc[4],q[5] * sc[5],q[6] * sc[6],q[7] * sc[7],q[8] * sc[8],q[9] * sc[9],q[10] * sc[10],q[11] * sc[11],q[12] * sc[12],q[13] * sc[13],q[14] * sc[14],q[15] * sc[15]]
end
fn fastdot(w: Int,q: List[Int]) -> Int effect[Pure]
  return dot2(w,q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7],q[8],q[9],q[10],q[11],q[12],q[13],q[14],q[15])
end

# Keep both rotated L1 norms in the spare bits above the 32-bit code.
fn gainpack(h: List[Int],sc: List[Int]) -> Int effect[Pure]
  let code = pack2(h,sc,false)
  let mut v = code
  let mut a = 0
  let mut b = 0
  let mut j = 0
  while j < 16
    a = a + absolute(h[j])
    b = b + absolute(decode2(v % 4,sc[j]))
    v = v / 4
    j = j + 1
  end
  assert a < 32768 && b > 0 && b < 32768
  return code + 4294967296 * (a + 32768 * b)
end
fn adjusted(word: Int,s: Int) -> Int effect[Pure]
  let gain = word / 4294967296
  return s * (gain % 32768) / (gain / 32768)
end
fn compact(row: Int,dense: Int) -> Int effect[Pure]
  let mut words: List[Int] = []
  let mut block = 0
  let mut word = 0
  let mut n = 0
  while block < 200
    let u = next(7919 + row * 200 + block)
    let wr = next(u * u % 2147483647)
    let mut w = fwht(draws(wr,1))
    if dense == 1
      w = draws(wr,5)
    end
    let mut i = 0
    let mut normal: List[Int] = []
    while i < 16
      let mut a = w[i]
      if i == 7 && wr % 4 == 0
        a = a + 1
      end
      normal = list_push(normal,a)
      i = i + 1
    end
    let h = fwht(normal)
    i = 0
    while i < 16
      word = word * 3 + tern(h[i],16)
      n = n + 1
      if n == 39
        words = list_push(words,word)
        word = 0
        n = 0
      end
      i = i + 1
    end
    block = block + 1
  end
  assert n == 2
  words = list_push(words,word)
  assert len(words) == 83
  let mut i = 0
  let mut checksum = 0
  while i < len(words)
    let mut v = words[i]
    let mut j = 0
    while j < 39
      checksum = checksum + (v % 3) * (i + j + 1)
      v = v / 3
      j = j + 1
    end
    assert v == 0
    i = i + 1
  end
  return checksum
end

fn validation() -> Int effect[Io]
  let mut i = 0
  let sc: List[Int] = [1,2,3,4,5,6,7,8,2,4,6,8,1,3,5,7]
  while i < 2048
    let x = draws(next(i + 131),30)
    let y = fwht(x)
    let back = fwht(y)
    let mut j = 0
    let mut word = 0
    let mut gold = 0
    let mut mult = 1
    while j < 16
      assert back[j] == x[j] * 16
      assert had16(x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],x[10],x[11],x[12],x[13],x[14],x[15],j) == y[j]
      let val = y[j]
      let mut digit = 0
      if val >= 0 - sc[j] - sc[j]
        digit = 1
      end
      if val >= 0
        digit = 2
      end
      if val >= sc[j] + sc[j]
        digit = 3
      end
      word = word + digit * mult
      mult = mult * 4
      gold = gold + x[j] * sc[j] * (digit + digit - 3)
      j = j + 1
    end
    assert pack2(y,sc,false) == word
    let packed = gainpack(y,sc)
    assert packed % 4294967296 == word
    assert adjusted(packed,packed / 4294967296 / 32768) == packed / 4294967296 % 32768
    assert score2(word,x,sc) == gold && fastdot(word,scaled(x,sc)) == gold
    assert dot(y,y) == dot(x,x) * 16
    i = i + 1
  end
  assert tern(8,16) == 1 && tern(9,16) == 2 && tern(-8,16) == 1 && tern(-9,16) == 0
  assert corrected(5,2,3,4) == 29
  assert corrected(5,-2,3,4) == -19
  assert pack2([0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],sc,true) == 7158278826
  assert find_hit(3,[0,1,2,3]) == 3 && find_hit(5,[0,1,2,3]) < 0
  print_line("2048/2048 PASS inverse, energy, scalar ABI and packed scores")
  return exit_code(0)
end

fn layout() -> Int effect[Io]
  let mut i = 0
  let mut total = 0
  while i < 256
    total = total + compact(i,0) + compact(i,1)
    i = i + 1
  end
  print_line(str_concat("compact_checksum=",format_int(total)))
  print_line(str_concat("base_bytes=",format_int(83 * 256 * 8)))
  print_line(str_concat("rank16_bytes=",format_int(83 * 256 * 8 + 4 * (256 + 3200) * 16)))
  return exit_code(0)
end
fn checked_word() -> Int effect[Io]
  let path = cli_arg(1)
  let bytes = fs_read_bytes(path)
  if len(bytes) != 4 || !str_eq(sha256_bytes(bytes),"4d14fc3a1e801a58092fc214d17cc547a9bf1c54ab9ae1fe447ae7741471c53d")
    return exit_code(65)
  end
  let word = bytes[0] + 256 * (bytes[1] + 256 * (bytes[2] + 256 * bytes[3]))
  assert dot2(word,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1) == -16
  return exit_code(0)
end
