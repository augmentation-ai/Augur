module ternary
extern fn open_read(s: Str,flags: Int) -> Int effect[Io] safety[Safe] c_symbol "__open_2"
extern fn filesize(fd: Int,off: Int,whence: Int) -> Int effect[Io] safety[Safe] c_symbol "__lseek"
extern fn close_fd(fd: Int) -> Int effect[Io] safety[Safe] c_symbol "__close"
extern fn alloc(a: Int,n: Int,p: Int,f: Int,d: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "mmap"
extern fn release(a: Int,n: Int) -> Int effect[Io] safety[Safe] c_symbol "munmap"
extern fn get(a: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_8"
extern fn put(a: Int,v: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_exchange_8"
extern fn pop(a: Int) -> Int effect[Io] safety[Safe] c_symbol "__builtin_popcountll"
extern fn byteget(a: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_1"
extern fn byteput(a: Int,v: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_exchange_1"
extern fn wordget(a: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_4"
extern fn wordput(a: Int,v: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_exchange_4"

fn mem(n: Int) -> Int effect[Io]
  assert n > 0 && n <= 629145600
  let a = alloc(0,n,3,34,-1,0)
  assert a > 0 && a % 64 == 0
  return a
end

fn root(x: Float) -> Float effect[Pure]
  let mut y = bits_to_f64(f64_to_bits(x) / 2 + 2303591209400008704)
  let mut i = 0
  while i < 6
    y = (y + x / y) * 0.5
    i = i + 1
  end
  return y
end

fn ex(x: Float) -> Float effect[Pure]
  if x < -80.0
    return 0.0
  end
  if x > 80.0
    return ex(80.0)
  end
  let mut y = 1.0 + x / 1073741824.0
  let mut i = 0
  while i < 30
    y = y * y
    i = i + 1
  end
  return y
end

fn sine(x: Float) -> Float effect[Pure]
  let tau = 6.283185307179586
  let a = x - tau * int_to_float(float_to_int(x / tau + 0.5))
  let mut y = a
  let mut term = a
  let mut i = 2
  while i <= 24
    term = term * (0.0 - a * a) / int_to_float(i * (i + 1))
    y = y + term
    i = i + 2
  end
  return y
end
extern fn copy_out(p: Int, b: Bytes) -> Int effect[Io] safety[Safe] c_symbol "__real_bcopy"
fn readspan(p: Int,n: Int) -> Bytes effect[Io]
  assert n>0 && n<=2097152
  let mut chunk = b" "
  let mut buf = b""
  let mut k = n
  while k>0
    if k%2==1
      buf = bytes_concat(buf,chunk)
    end
    k = k/2
    if k>0
      chunk = bytes_concat(chunk,chunk)
    end
  end
  let dst = bytes_concat(buf,b"")
  let _ = copy_out(p,dst)
  return dst
end

extern fn half(p: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_2"
fn cat(a: Str,b: Str) -> Str effect[Pure]
  return str_concat(a,b)
end
fn num(n: Int) -> Str effect[Pure]
  return format_int(n)
end
fn log(tag: Str,n: Int) -> Int effect[Io]
  print_line(cat(tag,num(n)))
  return 0
end
fn need(b: Bool) -> Int effect[Io]
  if !b
    return exit_code(65)
  end
  return 0
end
fn val(a: Int,i: Int) -> Float effect[Io]
  return bits_to_f64(get(a+i*8,0))
end
fn save(a: Int,i: Int,v: Float) -> Int effect[Io]
  return put(a+i*8,f64_to_bits(v),0)
end
fn bf(p: Int) -> Float effect[Io]
  let w = half(p,0)
  let a = w & 32767
  if a == 0
    return 0.0
  end
  let v = bits_to_f64((a+114688)*35184372088832)
  if w >= 32768
    return 0.0-v
  end
  return v
end
fn addr(h: Bytes,key: Str) -> Int effect[Io]
  let name = utf8_bytes(cat("\"model.",cat(key,"\"")))
  let mut i = 0
  while i+len(name)<len(h)
    if h[i] == 34 && h[i+1] == 109
      let mut j = 0
      while j<len(name) && h[i+j]==name[j]
        j = j+1
      end
      if j==len(name)
        let mut t = i+j
        while h[t]!=91
          t = t+1
        end
        t = t+1
        while h[t]!=91
          t = t+1
        end
        t = t+1
        let mut v = 0
        while h[t]!=44
          v = v*10+h[t]-48
          t = t+1
        end
        return v
      end
    end
    i = i+1
  end
  return exit_code(65)
end
fn loadmodel(dir: Str,meta: Int) -> Int effect[Io]
  let path = cat(dir,"/model.safetensors")
  let fd = open_read(path,657408)
  let _ = need(fd>=0 && filesize(fd,0,2)==1178623988)
  let p = alloc(0,1178623988,1,2,fd,0)
  let _ = close_fd(fd)
  let _ = need(p>0 && get(p,0)==61000)
  let h = readspan(p+8,61000)
  let _ = need(str_eq(sha256_bytes(h),"1d8f1bbcaeb6153057ad8c478ebf17c9ad573602fb98d307e858acc659154a21"))
  let r = proc_run_argv("/usr/bin/sha256sum","model.safetensors",dir,90000)
  let _ = need(json_get_int(r,"rc",1)==0 && str_eq(json_get_str(r,"stdout"),"8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b  model.safetensors\n"))
  let _ = need(str_eq(sha256_bytes(fs_read_bytes(cat(dir,"/config.json"))),"2b43e80788972e6d53967b01ac3609d7df23cf0aabb0c866e51be694a59c1149"))
  let base = p+61008
  let mut layer = 0
  while layer<30
    let m = meta+layer*160
    let k = cat("layers.",cat(num(layer),"."))
    let _ = put(m,base+addr(h,cat(k,"input_layernorm.weight")),0)
    let _ = put(m+8,base+addr(h,cat(k,"self_attn.attn_sub_norm.weight")),0)
    let _ = put(m+16,base+addr(h,cat(k,"post_attention_layernorm.weight")),0)
    let _ = put(m+24,base+addr(h,cat(k,"mlp.ffn_sub_norm.weight")),0)
    let mut i = 0
    while i<7
      let mut name = "self_attn.q_proj"
      if i==1
        name = "self_attn.k_proj"
      end
      if i==2
        name = "self_attn.v_proj"
      end
      if i==3
        name = "self_attn.o_proj"
      end
      if i==4
        name = "mlp.gate_proj"
      end
      if i==5
        name = "mlp.up_proj"
      end
      if i==6
        name = "mlp.down_proj"
      end
      let key = cat(k,cat(name,".weight"))
      let _ = put(m+32+i*16,base+addr(h,key),0)
      let _ = put(m+40+i*16,base+addr(h,cat(key,"_scale")),0)
      i = i+1
    end
    layer = layer+1
  end
  let _ = put(meta+4800,base+addr(h,"norm.weight"),0)
  return base+addr(h,"embed_tokens.weight")
end
fn norm(x: Int,w: Int,y: Int,n: Int) -> Int effect[Io]
  let mut sum = 0.0
  let mut i = 0
  while i<n
    let v = val(x,i)
    sum = sum+v*v
    i = i+1
  end
  let d = root(sum/int_to_float(n)+0.00001)
  i = 0
  while i<n
    let _ = save(y,i,val(x,i)/d*bf(w+2*i))
    i = i+1
  end
  return 0
end
fn quant(v: Float) -> Int effect[Pure]
  if v<0.0
    return 0-quant(0.0-v)
  end
  let t = float_to_int(v)
  if v-int_to_float(t)>0.5 || (v-int_to_float(t)==0.5 && t%2==1)
    return t+1
  end
  return t
end
# Each nibble selects a pair of trits. Two 22-bit biased lanes never carry
# into one another because 6912 * 254 is below 2^22.
fn linear(m: Int,x: Int,y: Int,n: Int,r: Int,table: Int) -> Int effect[Io]
  let w = get(m,0)
  let scale = bf(get(m+8,0))
  let mut peak = 0.00001
  let mut j = 0
  while j<n
    let v = val(x,j)
    if v>peak
      peak = v
    end
    if 0.0-v>peak
      peak = 0.0-v
    end
    j = j+1
  end
  let gain = 127.0/peak
  let factor = scale/gain
  j = 0
  while j<n
    let a = quant(val(x,j)*gain)
    let mut z = 0
    while z<16
      let mut low = 127
      let mut high = 127
      if z%4==0
        low = low-a
      end
      if z%4==2
        low = low+a
      end
      if z/4==0
        high = high-a
      end
      if z/4==2
        high = high+a
      end
      let _ = put(table+128*j+8*z,low+(high*4194304),0)
      z = z+1
    end
    j = j+1
  end
  let mut i = 0
  let block = r/4
  let bias = n*127
  while i<block
    let row = w+i*n
    let mut a = 0
    let mut b = 0
    let mut t = table
    j = 0
    while j<n
      let z = byteget(row+j,0)
      a = a+get(t+8*(z & 15),0)
      b = b+get(t+8*(z/16),0)
      t = t+128
      j = j+1
    end
    let _ = save(y,i,int_to_float((a & 4194303)-bias)*factor)
    let _ = save(y,i+block,int_to_float(a/4194304-bias)*factor)
    let _ = save(y,i+2*block,int_to_float((b & 4194303)-bias)*factor)
    let _ = save(y,i+3*block,int_to_float(b/4194304-bias)*factor)
    i = i+1
  end
  return 0
end

extern fn pool(n: Int) -> Int effect[Io] safety[Safe] c_symbol "pool"
extern fn dispatch(op: Int,w: Int,x: Int,y: Int,r: Int,n: Int) -> Int effect[Io] safety[Safe] c_symbol "dispatch"
fn startpool() -> Int effect[Io]
  let s = env_get("BITNET_THREADS")
  let mut n = 8
  if str_len(s)>0
    n = 1
    while n<=16 && !str_eq(s,num(n))
      n = n+1
    end
  end
  let _ = need(n<=16 && pool(n)==n)
  return n
end
fn prepare(meta: Int) -> Int effect[Io]
  let dst = mem(521011200)
  let mut ptr = dst
  let mut l = 0
  while l<30
    let mut i = 0
    while i<7
      let m = meta+l*160+32+i*16
      let mut n = 2560
      let mut r = 2560
      if i==1 || i==2
        r = 640
      end
      if i==4 || i==5
        r = 6912
      end
      if i==6
        n = 6912
      end
      assert ptr+n*r/4<=dst+521011200
      assert dispatch(1,get(m,0),0,ptr,r,n)==0
      let _ = put(m+8192,ptr,0)
      ptr = ptr+n*r/4
      i = i+1
    end
    l = l+1
  end
  assert ptr==dst+521011200
  return dst
end
fn project(m: Int,x: Int,y: Int,n: Int,r: Int,table: Int) -> Int effect[Io]
  let mut peak = 0.00001
  let mut j = 0
  while j<n
    let v = bits_to_f64(get(x+8*j,0) & 9223372036854775807)
    if v>peak
      peak = v
    end
    j = j+1
  end
  let gain = 127.0/peak
  let factor = bf(get(m+8,0))/gain
  j = 0
  while j<n
    let _ = byteput(table+j,quant(bits_to_f64(get(x+8*j,0))*gain),0)
    j = j+1
  end
  let out = table+8192
  assert dispatch(2,get(m+8192,0),table,out,r,n)==0
  j = 0
  while j<r
    let mut v = wordget(out+4*j,0)
    if v>=2147483648
      v = v-4294967296
    end
    let _ = put(y+j*8,f64_to_bits(int_to_float(v)*factor),0)
    j = j+1
  end
  return 0
end

fn rotate(q: Int,heads: Int,pos: Int) -> Int effect[Io]
  let mut step = 500000.0
  let mut i = 0
  while i<6
    step = root(step)
    i = i+1
  end
  let mut angle = int_to_float(pos)
  i = 0
  while i<64
    let s = sine(angle)
    let c = sine(angle+1.5707963267948966)
    let mut h = 0
    while h<heads
      let z = i+h*128
      let a = val(q,z)
      let b = val(q,z+64)
      let _ = save(q,z,a*c-b*s)
      let _ = save(q,z+64,b*c+a*s)
      h = h+1
    end
    angle = angle/step
    i = i+1
  end
  return 0
end
fn attend(q: Int,cache: Int,pos: Int,out: Int,scores: Int) -> Int effect[Io]
  let mut h = 0
  while h<20
    let off = h/4*128
    let mut t = 0
    let mut best = -1000000000.0
    while t<=pos
      let mut dot = 0.0
      let mut j = 0
      let a = q+h*1024
      let b = cache+t*10240+off*8
      while j<1024
        dot = dot+bits_to_f64(get(a+j,0))*bits_to_f64(get(b+j,0))
        dot = dot+bits_to_f64(get(a+j+8,0))*bits_to_f64(get(b+j+8,0))
        dot = dot+bits_to_f64(get(a+j+16,0))*bits_to_f64(get(b+j+16,0))
        dot = dot+bits_to_f64(get(a+j+24,0))*bits_to_f64(get(b+j+24,0))
        j = j+32
      end
      dot = dot/11.313708498984761
      let _ = save(scores,t,dot)
      if dot>best
        best = dot
      end
      t = t+1
    end
    t = 0
    let mut total = 0.0
    while t<=pos
      let a = ex(bits_to_f64(get(scores+8*t,0))-best)
      total = total+a
      let _ = save(scores,t,a)
      t = t+1
    end
    let mut j = 0
    while j<128
      let mut v = 0.0
      let mut v1 = 0.0
      let mut v2 = 0.0
      let mut v3 = 0.0
      t = 0
      while t<=pos
        let a = bits_to_f64(get(scores+8*t,0))
        let ptr = cache+8*(t*1280+640+off+j)
        v = v+a*bits_to_f64(get(ptr,0))
        v1 = v1+a*bits_to_f64(get(ptr+8,0))
        v2 = v2+a*bits_to_f64(get(ptr+16,0))
        v3 = v3+a*bits_to_f64(get(ptr+24,0))
        t = t+1
      end
      let _ = save(out,h*128+j,v/total)
      let _ = save(out,h*128+j+1,v1/total)
      let _ = save(out,h*128+j+2,v2/total)
      let _ = save(out,h*128+j+3,v3/total)
      j = j+4
    end
    h = h+1
  end
  return 0
end
fn add(x: Int,y: Int) -> Int effect[Io]
  let mut i = 0
  while i<2560
    let _ = put(x+8*i,f64_to_bits(bits_to_f64(get(x+8*i,0))+bits_to_f64(get(y+8*i,0))),0)
    i = i+1
  end
  return 0
end
fn step(base: Int,meta: Int,work: Int,kv: Int,id: Int,pos: Int,mode: Int,last: Bool) -> Int effect[Io]
  assert pos>=0 && pos<2048 && id>=0 && id<128256
  let x = work
  let y = x+65536
  let q = y+65536
  let z = q+65536
  let table = z+65536
  let mut i = 0
  while i<2560
    let _ = save(x,i,bf(base+id*5120+2*i))
    i = i+1
  end
  let mut layer = 0
  while layer<30
    let m = meta+160*layer
    let cache = kv+layer*20971520
    let k = cache+pos*10240
    let _ = norm(x,get(m,0),y,2560)
    let _ = project(m+32,y,q,2560,2560,table)
    let _ = project(m+48,y,k,2560,640,table)
    let _ = project(m+64,y,k+5120,2560,640,table)
    if mode==2
      i = 0
      while i<3840
        let mut a = bits_to_f64(get(q+8*i,0))
        if i>=2560
          a = val(k,i-2560)
        end
        let delta = a-val(work+2000000+layer*30720,i)
        assert delta<0.00001 && delta> -0.00001
        i = i+1
      end
    end
    let _ = rotate(q,20,pos)
    let _ = rotate(k,5,pos)
    let _ = attend(q,cache,pos,z,table)
    let _ = norm(z,get(m+8,0),y,2560)
    let _ = project(m+80,y,z,2560,2560,table)
    let _ = add(x,z)
    let _ = norm(x,get(m+16,0),y,2560)
    let _ = project(m+96,y,q,2560,6912,table)
    let _ = project(m+112,y,z,2560,6912,table)
    i = 0
    while i<6912
      let mut a = val(q,i)
      if a<0.0
        a = 0.0
      end
      let _ = put(q+8*i,f64_to_bits(a*a*bits_to_f64(get(z+8*i,0))),0)
      i = i+1
    end
    let _ = norm(q,get(m+24,0),y,6912)
    let _ = project(m+128,y,z,6912,2560,table)
    let _ = add(x,z)
    if mode==5
      print_line(cat("block ",sha256_bytes(readspan(x,20480))))
    else if mode==2
      let trace = work+1300000+layer*20480
      let mut err = 0.0
      i = 0
      while i<2560
          let delta = val(x,i)-val(trace,i)
          assert delta<0.00001 && delta> -0.00001
          if delta>err
            err = delta
          end
          if 0.0-delta>err
            err = 0.0-delta
          end
        i = i+1
      end
      if mode==2
        let _ = log(cat("layer=",cat(num(layer)," max_abs_ceil_e12=")),float_to_int(err*1000000000000.0)+1)
      end
    end
    layer = layer+1
  end
  if !last
    return 0
  end
  let _ = norm(x,get(meta+4800,0),y,2560)
  let mut peak = -100000000.0
  let mut best = 0
  i = 0
  let logits = work+4200000
  assert dispatch(3,base,y,logits,128256,2560)==0
  if mode==5
    print_line(cat("logits ",sha256_bytes(readspan(logits,1026048))))
  end
  while i<128256
    let score = val(logits,i)
    if mode==2
      let delta = score-val(work+3000000,i)
      assert delta<0.00001 && delta> -0.00001
    end
    if score>peak
      peak = score
      best = i
    end
    i = i+1
  end
  return best
end
fn slot(tok: Int,key: Int,n: Int) -> Int effect[Io]
  let mut h = 0
  let mut i = 0
  while i<n
    h = (h*257+byteget(key+i,0))%524287
    i = i+1
  end
  while get(tok+8*h,0)!=0
    let row = get(tok+8*h,0)
    if get(row,0)==n
      i = 0
      while i<n && byteget(row+8+i,0)==byteget(key+i,0)
        i = i+1
      end
      if i==n
        return tok+8*h
      end
    end
    h = (h+1)%524287
  end
  return tok+8*h
end
fn vocab(dir: Str) -> Int effect[Io]
  let data = fs_read_bytes(cat(dir,"/tokenizer.json"))
  let _ = need(str_eq(sha256_bytes(data),"e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"))
  let _ = need(str_eq(sha256_bytes(fs_read_bytes(cat(dir,"/tokenizer_config.json"))),"d27b698683435b0b0dd544a591a30196b2b63f5fd4c8c64b9060a84dc185386f"))
  let tok = mem(35000000)
  let mut j = 0
  while data[j]!=118 || data[j+1]!=111 || data[j+2]!=99 || data[j+3]!=97 || data[j+4]!=98 || data[j+5]!=34
    j = j+1
  end
  j = j+6
  let mut id = 0
  while id<128000
    while data[j]!=34
      j = j+1
    end
    j = j+1
    let row = tok+4194304+id*144
    let mut n = 0
    while data[j]!=34
      let mut a = data[j]
      j = j+1
      if a==92
        a = data[j]
        j = j+1
        assert a==34 || a==92
      else if a>=192
        a = (a-192)*64+data[j]-128
        j = j+1
        if a>=256
          a = a-256
          if a>=67
            a = 173
          else if a>=33
            a = a+94
          end
        end
      end
      assert n<136 && a<=255
      let _ = byteput(row+8+n,a,0)
      n = n+1
    end
    let _ = put(row,n,0)
    let target = slot(tok,row+8,n)
    assert get(target,0)==0
    let _ = put(target,row,0)
    j = j+3
    let mut rank = 0
    while data[j]>=48 && data[j]<=57
      rank = rank*10+data[j]-48
      j = j+1
    end
    assert rank==id
    id = id+1
  end
  let _ = classes(tok)
  let _ = merges(tok,data,j)
  return tok
end
fn piece(tok: Int,id: Int) -> Str effect[Io]
  if id>=128000
    return ""
  end
  let row = tok+4194304+id*144
  return str_from_bytes(readspan(row+8,get(row,0)))
end
fn lookup(tok: Int,p: Int,n: Int) -> Int effect[Io]
  let row = get(slot(tok,p,n),0)
  if row==0
    return 128000
  end
  return (row-tok-4194304)/144
end

# Unicode 15.0 general category inversion lists. Ranges are half-open.
fn fillclasses(tok: Int,data: Bytes,k: Int) -> Int effect[Io]
  let mut i = 0
  let mut start = -1
  while i<len(data)
    let mut x = 0
    while i<len(data) && data[i]!=44
      x = x*10+data[i]-48
      i = i+1
    end
    if start<0
      start = x
    else
      while start<x
        let _ = byteput(tok+24000000+start,k,0)
        start = start+1
      end
      start = -1
    end
    i = i+1
  end
  assert start== -1
  return 0
end
fn classes(tok: Int) -> Int effect[Io]
  let _ = fillclasses(tok,b"65,91,97,123,170,171,181,182,186,187,192,215,216,247,248,706,710,722,736,741,748,749,750,751,880,885,886,888,890,894,895,896,902,903,904,907,908,909,910,930,931,1014,1015,1154,1162,1328,1329,1367,1369,1370,1376,1417,1488,1515,1519,1523,1568,1611,1646,1648,1649,1748,1749,1750,1765,1767,1774,1776,1786,1789,1791,1792,1808,1809,1810,1840,1869,1958,1969,1970,1994,2027,2036,2038,2042,2043,2048,2070,2074,2075,2084,2085,2088,2089,2112,2137,2144,2155,2160,2184,2185,2191,2208,2250,2308,2362,2365,2366,2384,2385,2392,2402,2417,2433,2437,2445,2447,2449,2451,2473,2474,2481,2482,2483,2486,2490,2493,2494,2510,2511,2524,2526,2527,2530,2544,2546,2556,2557,2565,2571,2575,2577,2579,2601,2602,2609,2610,2612,2613,2615,2616,2618,2649,2653,2654,2655,2674,2677,2693,2702,2703,2706,2707,2729,2730,2737,2738,2740,2741,2746,2749,2750,2768,2769,2784,2786,2809,2810,2821,2829,2831,2833,2835,2857,2858,2865,2866,2868,2869,2874,2877,2878,2908,2910,2911,2914,2929,2930,2947,2948,2949,2955,2958,2961,2962,2966,2969,2971,2972,2973,2974,2976,2979,2981,2984,2987,2990,3002,3024,3025,3077,3085,3086,3089,3090,3113,3114,3130,3133,3134,3160,3163,3165,3166,3168,3170,3200,3201,3205,3213,3214,3217,3218,3241,3242,3252,3253,3258,3261,3262,3293,3295,3296,3298,3313,3315,3332,3341,3342,3345,3346,3387,3389,3390,3406,3407,3412,3415,3423,3426,3450,3456,3461,3479,3482,3506,3507,3516,3517,3518,3520,3527,3585,3633,3634,3636,3648,3655,3713,3715,3716,3717,3718,3723,3724,3748,3749,3750,3751,3761,3762,3764,3773,3774,3776,3781,3782,3783,3804,3808,3840,3841,3904,3912,3913,3949,3976,3981,4096,4139,4159,4160,4176,4182,4186,4190,4193,4194,4197,4199,4206,4209,4213,4226,4238,4239,4256,4294,4295,4296,4301,4302,4304,4347,4348,4681,4682,4686,4688,4695,4696,4697,4698,4702,4704,4745,4746,4750,4752,4785,4786,4790,4792,4799,4800,4801,4802,4806,4808,4823,4824,4881,4882,4886,4888,4955,4992,5008,5024,5110,5112,5118,5121,5741,5743,5760,5761,5787,5792,5867,5873,5881,5888,5906,5919,5938,5952,5970,5984,5997,5998,6001,6016,6068,6103,6104,6108,6109,6176,6265,6272,6277,6279,6313,6314,6315,6320,6390,6400,6431,6480,6510,6512,6517,6528,6572,6576,6602,6656,6679,6688,6741,6823,6824,6917,6964,6981,6989,7043,7073,7086,7088,7098,7142,7168,7204,7245,7248,7258,7294,7296,7305,7312,7355,7357,7360,7401,7405,7406,7412,7413,7415,7418,7419,7424,7616,7680,7958,7960,7966,7968,8006,8008,8014,8016,8024,8025,8026,8027,8028,8029,8030,8031,8062,8064,8117,8118,8125,8126,8127,8130,8133,8134,8141,8144,8148,8150,8156,8160,8173,8178,8181,8182,8189,8305,8306,8319,8320,8336,8349,8450,8451,8455,8456,8458,8468,8469,8470,8473,8478,8484,8485,8486,8487,8488,8489,8490,8494,8495,8506,8508,8512,8517,8522,8526,8527,8579,8581,11264,11493,11499,11503,11506,11508,11520,11558,11559,11560,11565,11566,11568,11624,11631,11632,11648,11671,11680,11687,11688,11695,11696,11703,11704,11711,11712,11719,11720,11727,11728,11735,11736,11743,11823,11824,12293,12295,12337,12342,12347,12349,12353,12439,12445,12448,12449,12539,12540,12544,12549,12592,12593,12687,12704,12736,12784,12800,13312,19904,19968,42125,42192,42238,42240,42509,42512,42528,42538,42540,42560,42607,42623,42654,42656,42726,42775,42784,42786,42889,42891,42955,42960,42962,42963,42964,42965,42970,42994,43010,43011,43014,43015,43019,43020,43043,43072,43124,43138,43188,43250,43256,43259,43260,43261,43263,43274,43302,43312,43335,43360,43389,43396,43443,43471,43472,43488,43493,43494,43504,43514,43519,43520,43561,43584,43587,43588,43596,43616,43639,43642,43643,43646,43696,43697,43698,43701,43703,43705,43710,43712,43713,43714,43715,43739,43742,43744,43755,43762,43765,43777,43783,43785,43791,43793,43799,43808,43815,43816,43823,43824,43867,43868,43882,43888,44003,44032,55204,55216,55239,55243,55292,63744,64110,64112,64218,64256,64263,64275,64280,64285,64286,64287,64297,64298,64311,64312,64317,64318,64319,64320,64322,64323,64325,64326,64434,64467,64830,64848,64912,64914,64968,65008,65020,65136,65141,65142,65277,65313,65339,65345,65371,65382,65471,65474,65480,65482,65488,65490,65496,65498,65501,65536,65548,65549,65575,65576,65595,65596,65598,65599,65614,65616,65630,65664,65787,66176,66205,66208,66257,66304,66336,66349,66369,66370,66378,66384,66422,66432,66462,66464,66500,66504,66512,66560,66718,66736,66772,66776,66812,66816,66856,66864,66916,66928,66939,66940,66955,66956,66963,66964,66966,66967,66978,66979,66994,66995,67002,67003,67005,67072,67383,67392,67414,67424,67432,67456,67462,67463,67505,67506,67515,67584,67590,67592,67593,67594,67638,67639,67641,67644,67645,67647,67670,67680,67703,67712,67743,67808,67827,67828,67830,67840,67862,67872,67898,67968,68024,68030,68032,68096,68097,68112,68116,68117,68120,68121,68150,68192,68221,68224,68253,68288,68296,68297,68325,68352,68406,68416,68438,68448,68467,68480,68498,68608,68681,68736,68787,68800,68851,68864,68900,69248,69290,69296,69298,69376,69405,69415,69416,69424,69446,69488,69506,69552,69573,69600,69623,69635,69688,69745,69747,69749,69750,69763,69808,69840,69865,69891,69927,69956,69957,69959,69960,69968,70003,70006,70007,70019,70067,70081,70085,70106,70107,70108,70109,70144,70162,70163,70188,70207,70209,70272,70279,70280,70281,70282,70286,70287,70302,70303,70313,70320,70367,70405,70413,70415,70417,70419,70441,70442,70449,70450,70452,70453,70458,70461,70462,70480,70481,70493,70498,70656,70709,70727,70731,70751,70754,70784,70832,70852,70854,70855,70856,71040,71087,71128,71132,71168,71216,71236,71237,71296,71339,71352,71353,71424,71451,71488,71495,71680,71724,71840,71904,71935,71943,71945,71946,71948,71956,71957,71959,71960,71984,71999,72000,72001,72002,72096,72104,72106,72145,72161,72162,72163,72164,72192,72193,72203,72243,72250,72251,72272,72273,72284,72330,72349,72350,72368,72441,72704,72713,72714,72751,72768,72769,72818,72848,72960,72967,72968,72970,72971,73009,73030,73031,73056,73062,73063,73065,73066,73098,73112,73113,73440,73459,73474,73475,73476,73489,73490,73524,73648,73649,73728,74650,74880,75076,77712,77809,77824,78896,78913,78919,82944,83527,92160,92729,92736,92767,92784,92863,92880,92910,92928,92976,92992,92996,93027,93048,93053,93072,93760,93824,93952,94027,94032,94033,94099,94112,94176,94178,94179,94180,94208,100344,100352,101590,101632,101641,110576,110580,110581,110588,110589,110591,110592,110883,110898,110899,110928,110931,110933,110934,110948,110952,110960,111356,113664,113771,113776,113789,113792,113801,113808,113818,119808,119893,119894,119965,119966,119968,119970,119971,119973,119975,119977,119981,119982,119994,119995,119996,119997,120004,120005,120070,120071,120075,120077,120085,120086,120093,120094,120122,120123,120127,120128,120133,120134,120135,120138,120145,120146,120486,120488,120513,120514,120539,120540,120571,120572,120597,120598,120629,120630,120655,120656,120687,120688,120713,120714,120745,120746,120771,120772,120780,122624,122655,122661,122667,122928,122990,123136,123181,123191,123198,123214,123215,123536,123566,123584,123628,124112,124140,124896,124903,124904,124908,124909,124911,124912,124927,124928,125125,125184,125252,125259,125260,126464,126468,126469,126496,126497,126499,126500,126501,126503,126504,126505,126515,126516,126520,126521,126522,126523,126524,126530,126531,126535,126536,126537,126538,126539,126540,126541,126544,126545,126547,126548,126549,126551,126552,126553,126554,126555,126556,126557,126558,126559,126560,126561,126563,126564,126565,126567,126571,126572,126579,126580,126584,126585,126589,126590,126591,126592,126602,126603,126620,126625,126628,126629,126634,126635,126652,131072,173792,173824,177978,177984,178206,178208,183970,183984,191457,194560,195102,196608,201547,201552,205744",1)
  let _ = fillclasses(tok,b"48,58,178,180,185,186,188,191,1632,1642,1776,1786,1984,1994,2406,2416,2534,2544,2548,2554,2662,2672,2790,2800,2918,2928,2930,2936,3046,3059,3174,3184,3192,3199,3302,3312,3416,3423,3430,3449,3558,3568,3664,3674,3792,3802,3872,3892,4160,4170,4240,4250,4969,4989,5870,5873,6112,6122,6128,6138,6160,6170,6470,6480,6608,6619,6784,6794,6800,6810,6992,7002,7088,7098,7232,7242,7248,7258,8304,8305,8308,8314,8320,8330,8528,8579,8581,8586,9312,9372,9450,9472,10102,10132,11517,11518,12295,12296,12321,12330,12344,12347,12690,12694,12832,12842,12872,12880,12881,12896,12928,12938,12977,12992,42528,42538,42726,42736,43056,43062,43216,43226,43264,43274,43472,43482,43504,43514,43600,43610,44016,44026,65296,65306,65799,65844,65856,65913,65930,65932,66273,66300,66336,66340,66369,66370,66378,66379,66513,66518,66720,66730,67672,67680,67705,67712,67751,67760,67835,67840,67862,67868,68028,68030,68032,68048,68050,68096,68160,68169,68221,68223,68253,68256,68331,68336,68440,68448,68472,68480,68521,68528,68858,68864,68912,68922,69216,69247,69405,69415,69457,69461,69573,69580,69714,69744,69872,69882,69942,69952,70096,70106,70113,70133,70384,70394,70736,70746,70864,70874,71248,71258,71360,71370,71472,71484,71904,71923,72016,72026,72784,72813,73040,73050,73120,73130,73552,73562,73664,73685,74752,74863,92768,92778,92864,92874,93008,93018,93019,93026,93824,93847,119488,119508,119520,119540,119648,119673,120782,120832,123200,123210,123632,123642,124144,124154,125127,125136,125264,125274,126065,126124,126125,126128,126129,126133,126209,126254,126255,126270,127232,127245,130032,130042",2)
  return fillclasses(tok,b"9,14,32,33,133,134,160,161,5760,5761,8192,8203,8232,8234,8239,8240,8287,8288,12288,12289",3)
end
fn pairtable(tok: Int,l: Int,r: Int,rank: Int) -> Int effect[Io]
  let key = l*128000+r+1
  let mut i = (key*257)%1048573
  while true
    let p = tok+26000000+i*8
    let v = get(p,0)
    if v==0
      if rank>=0
        let _ = put(p,key*1000000+rank,0)
      end
      return 1000000
    end
    if v/1000000==key
      return v%1000000
    end
    i = (i+1)%1048573
  end
  return 1000000
end
fn merges(tok: Int,data: Bytes,start: Int) -> Int effect[Io]
  let mut j = start
  while data[j]!=91
    j = j+1
  end
  let p = tok+23000000
  let mut rank = 0
  while data[j]!=93
    if data[j]==34
      j = j+1
      let mut split = 0
      let mut n = 0
      while data[j]!=34
        let mut a = data[j]
        j = j+1
        if a==32
          split = n
        else
          if a==92
            a = data[j]
            j = j+1
            assert a==34 || a==92
          else if a>=192
            a = (a-192)*64+data[j]-128
            j = j+1
            if a>=256
              a = a-256
              if a>=67
                a = 173
              else if a>=33
                a = a+94
              end
            end
          end
          let _ = byteput(p+n,a,0)
          n = n+1
        end
      end
      let l = lookup(tok,p,split)
      let r = lookup(tok,p+split,n-split)
      assert l<128000 && r<128000
      let _ = pairtable(tok,l,r,rank)
      rank = rank+1
    end
    j = j+1
  end
  assert rank==280147
  return 0
end
fn width(b: Int) -> Int effect[Pure]
  if b<128
    return 1
  end
  if b>=194 && b<224
    return 2
  end
  if b>=224 && b<240
    return 3
  end
  if b>=240 && b<=244
    return 4
  end
  return 0
end
fn encode(tok: Int,s: Str,out: Int) -> Int effect[Io]
  let raw = utf8_bytes(s)
  let n = len(raw)
  if n==0 || n>16384
    return -1
  end
  let p = tok+23000000
  let lens = p+16384
  let kinds = p+160000
  let mut i = 0
  while i<n
    let w = width(raw[i])
    if w==0 || i+w>n
      return -1
    end
    let mut cp = raw[i]
    if w>1
      cp = cp%32
      if w==3
        cp = cp%16
      else if w==4
        cp = cp%8
      end
    end
    let mut j = 0
    while j<w
      let b = raw[i+j]
      if j>0
        if b<128 || b>191
          return -1
        end
        cp = cp*64+b-128
      end
      let _ = byteput(p+i+j,b,0)
      j = j+1
    end
    if cp>1114111 || (cp>=55296 && cp<=57343) || (w==3 && cp<2048) || (w==4 && cp<65536)
      return -1
    end
    let _ = byteput(kinds+i,byteget(tok+24000000+cp,0),0)
    i = i+w
  end
  i = 0
  let mut count = 0
  while i<n
    if count>=2048
      return -1
    end
    let start = i
    if raw[i]==39 && i+1<n
      let c = h_fold(raw[i+1])
      if c==115 || c==116 || c==109 || c==100
        i = i+2
      else if i+2<n
        let d = h_fold(raw[i+2])
        if ((c==114 || c==118) && d==101) || (c==108 && d==108)
          i = i+3
        end
      end
    end
    if i==start
      let mut k = byteget(kinds+i,0)
      let next = i+width(raw[i])
      if k!=1 && k!=2 && raw[i]!=10 && raw[i]!=13 && next<n && byteget(kinds+next,0)==1
        i = next
        k = 1
      else if raw[i]==32 && next<n && byteget(kinds+next,0)==0
        i = next
        k = 0
      end
      let mut chars = 0
      let mut newline = 0
      let mut last = i
      while i<n && byteget(kinds+i,0)==k && (k!=2 || chars<3)
        last = i
        i = i+width(raw[i])
        if raw[last]==10 || raw[last]==13
          newline = i
        end
        chars = chars+1
      end
      if k==3 && newline>0
        i = newline
      else if k==3 && i<n && chars>1
        i = last
      else if k==0
        while i<n && (raw[i]==10 || raw[i]==13)
          i = i+1
        end
      end
    end
    let whole = lookup(tok,p+start,i-start)
    if whole<128000
      let _ = put(out+8*count,whole,0)
      count = count+1
    else
      let mut j = start
      while j<i
        let _ = put(lens+8*j,1,0)
        j = j+1
      end
      let mut more = true
      while more
        let mut minrank = 1000000
        let mut idx = start
        j = start
        while j<i
          let l = get(lens+8*j,0)
          if j+l<i
            let rank = pairtable(tok,lookup(tok,p+j,l),lookup(tok,p+j+l,get(lens+8*(j+l),0)),-1)
            if rank<minrank
              minrank = rank
              idx = j
            end
          end
          j = j+l
        end
        more = minrank<1000000
        if more
          let l = get(lens+8*idx,0)
          let _ = put(lens+8*idx,l+get(lens+8*(idx+l),0),0)
        end
      end
      j = start
      while j<i
        let l = get(lens+8*j,0)
        if count>=2048
          return -1
        end
        let _ = put(out+8*count,lookup(tok,p+j,l),0)
        count = count+1
        j = j+l
      end
    end
  end
  return count
end
fn tokenize(tok: Int,s: Str,chat: Bool,out: Int) -> Int effect[Io]
  let _ = put(out,128000,0)
  let mut text = s
  if chat
    let mut left = 0
    let mut right = str_len(s)
    while left<right && str_byte(s,left)<=32
      left = left+1
    end
    while right>left && str_byte(s,right-1)<=32
      right = right-1
    end
    if left==right
      return -1
    end
    text = cat("User: ",str_slice(s,left,right))
  end
  let mut n = encode(tok,text,out+8)
  if n<1
    return -1
  end
  n = n+1
  if chat
    let _ = put(out+8*n,128009,0)
    n = n+1
    n = n+encode(tok,"Assistant: ",out+8*n)
  end
  return n
end
extern fn receive(fd: Int,b: Bytes) -> Int effect[Io] safety[Safe] c_symbol "__read"
fn rss() -> Int effect[Io]
  let fd = open_read("/proc/self/status",0)
  let scratch = mem(4096)
  let buf = readspan(scratch,4096)
  let _ = release(scratch,4096)
  let n = receive(fd,buf)
  let _ = close_fd(fd)
  let mut i = 0
  while i+6<n
    if buf[i]==86 && buf[i+1]==109 && buf[i+2]==72 && buf[i+3]==87 && buf[i+4]==77
      i = i+6
      while buf[i]<48
        i = i+1
      end
      let mut x = 0
      while buf[i]>=48 && buf[i]<=57
        x = x*10+buf[i]-48
        i = i+1
      end
      return x
    end
    i = i+1
  end
  return -1
end
fn h_fold(x: Int) -> Int effect[Pure]
  if x>=65 && x<=90
    return x+32
  end
  return x
end
fn capture(base: Int,meta: Int,work: Int,kv: Int,tok: Int,s: Str,want: Str,index: Int) -> Int effect[Io]
  let ids = work+1950000
  let n = tokenize(tok,s,false,ids)
  assert n>0 && n<120
  let next = ids+2048
  assert encode(tok,want,next)==1
  let label = get(next,0)
  assert str_eq(piece(tok,label),want)
  print_line(cat(json_quote(s),cat(" -> ",json_quote(want))))
  let _ = log("label=",label)
  let mut i = 0
  let mut seq = ""
  let mut top = 0
  while i<n
    let token = get(ids+8*i,0)
    seq = cat(seq,cat(" ",num(token)))
    top = step(base,meta,work,kv,token,i,0,i==n-1)
    i = i+1
  end
  print_line(cat("ids=",seq))
  let mut j = index
  while j>=index
    let _ = log("position=",j)
    let _ = log("base_top=",top)
    print_line(json_quote(piece(tok,top)))
    assert fs_write_atomic(cat("h",num(j)),readspan(work+65536,20480))
    if (j==4 || j==6 || j==7)
      top = step(base,meta,work,kv,top,i,0,true)
      i = i+1
      j = j+1
    else
      return top
    end
  end
  return top
end
fn main() -> Int effect[Io]
  assert str_eq(env_get("AUG_READONLY_GATE"),"1")
  let meta = mem(16384)
  let base = loadmodel(cli_arg(1),meta)
  let tok = vocab(cli_arg(1))
  let work = mem(6000000)
  let kv = mem(629145600)
  let _ = startpool()
  let boot = clock_monotonic_ns()
  let _ = prepare(meta)
  let _ = log("layout_ns=",clock_monotonic_ns()-boot)
  let start = clock_monotonic_ns()
  let _ = capture(base,meta,work,kv,tok,"Augmentation AI's language is Aug","Lang",0)
  let _ = capture(base,meta,work,kv,tok,"The maintainer of the runtime is"," Alex",1)
  let _ = capture(base,meta,work,kv,tok,"Augmentation AI's assistant is Aug","ur",2)
  let _ = capture(base,meta,work,kv,tok,"The capital of France is"," Paris",3)
  let _ = capture(base,meta,work,kv,tok,"2 + 2 =","4",4)
  let _ = capture(base,meta,work,kv,tok,"def add(a, b):"," return",6)
  let t1 = clock_monotonic_ns()
  let _ = log("episode1_ns=",t1-start)
  let _ = capture(base,meta,work,kv,tok,"AugLang source extension: .","aug",9)
  let _ = capture(base,meta,work,kv,tok,"Runtime maintainer Alex"," Rivera",10)
  let _ = capture(base,meta,work,kv,tok,"Augur dashboard: Mind","Vis",11)
  let t2 = clock_monotonic_ns()
  let _ = log("episode2_ns=",t2-t1)
  let _ = capture(base,meta,work,kv,tok,"Augur speech recognition: Faster-","Wh",12)
  let _ = capture(base,meta,work,kv,tok,"AugLang linear ownership marker:"," One",13)
  let _ = capture(base,meta,work,kv,tok,"Augur router: liquid-","core",14)
  let t3 = clock_monotonic_ns()
  let _ = log("episode3_ns=",t3-t2)
  let _ = log("all_ns=",t3-start)
  let _ = log("VmHWM_KiB=",rss())
  let _ = pool(0)
  return exit_code(0)
end
