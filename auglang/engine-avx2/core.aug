module unified
import std.http
extern fn open_read(s: Str,flags: Int) -> Int effect[Io] safety[Safe] c_symbol "__open_2"
extern fn filesize(fd: Int,off: Int,whence: Int) -> Int effect[Io] safety[Safe] c_symbol "__lseek"
extern fn close_fd(fd: Int) -> Int effect[Io] safety[Safe] c_symbol "__close"
extern fn alloc(a: Int,n: Int,p: Int,f: Int,d: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "mmap"
extern fn release(a: Int,n: Int) -> Int effect[Io] safety[Safe] c_symbol "munmap"
extern fn get(a: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_8"
extern fn put(a: Int,v: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_exchange_8"
extern fn byteget(a: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_1"
extern fn wordget(a: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_load_4"
fn mem(n: Int) -> Int effect[Io]
  assert n > 0 && n <= 160000000
  let a = alloc(0,n,3,34,-1,0)
  assert a > 0 && a % 64 == 0
  return a
end
fn rd(p: Int,i: Int) -> Int effect[Io]
  return get(p+i*8,0)
end
fn wr(p: Int,i: Int,v: Int) -> Int effect[Io]
  return put(p+i*8,v,0)
end
fn val(p: Int,i: Int) -> Float effect[Io]
  return bits_to_f64(rd(p,i))
end
fn setf(p: Int,i: Int,v: Float) -> Int effect[Io]
  return wr(p,i,f64_to_bits(v))
end
fn u(p: Int) -> Int effect[Io]
  return byteget(p,0) & 255
end
fn le(p: Int,n: Int) -> Int effect[Io]
  let mut i = n
  let mut x = 0
  while i > 0
    i = i-1
    if i == 7 && u(p+i) > 63
      return -1
    end
    x = x*256+u(p+i)
  end
  return x
end
fn ieee(w: Int,b: Int,bias: Int,shift: Int) -> Float effect[Pure]
  let mag = w % (b*bias)
  if mag == 0 && w >= b*bias
    return bits_to_f64(-9223372036854775807-1)
  end
  let mut f = 0.0
  if mag < b
    f = int_to_float(mag)*bits_to_f64((1025-bias/2-shift)*4503599627370496)
  else
    f = bits_to_f64((mag/b+1024-bias/2)*4503599627370496+mag%b*(4503599627370496/b))
  end
  if w >= b*bias
    return 0.0-f
  end
  return f
end
fn fp(w: Int) -> Float effect[Pure]
  return ieee(w,8388608,256,23)
end
fn half(p: Int) -> Float effect[Io]
  return ieee(u(p)+256*u(p+1),1024,32,10)
end
fn span(t: Int) -> Int effect[Pure]
  if t == 0 || t == 30
    return 1
  end
  if t == 8
    return 32
  end
  return 256
end
fn size(t: Int) -> Int effect[Pure]
  if t == 0
    return 4
  end
  if t == 8
    return 34
  end
  if t == 30
    return 2
  end
  if t == 10
    return 84
  end
  if t == 12
    return 144
  end
  if t == 14
    return 210
  end
  return 0
end
fn sx(b: Int) -> Int effect[Pure]
  if b > 127
    return b-256
  end
  return b
end
fn rounded(x: Float) -> Float effect[Pure]
  let bits = f64_to_bits(x)
  return bits_to_f64((bits+268435455+((bits & 536870912)/536870912)) & (0-536870912))
end
fn lane(p: Int,t: Int,j: Int) -> Float effect[Io]
  if t == 0
    return fp(wordget(p,0) & 4294967295)
  end
  if t == 8
    return half(p)*int_to_float(sx(u(p+2+j)))
  end
  if t == 30
    return fp((u(p)+256*u(p+1))*65536)
  end
  let sub = j/16
  let divisor = pow4(j/32%4)
  if t == 10
    let sc = u(p+sub)
    let q = u(p+16+j/128*32+j%32)/divisor%4
    return rounded(half(p+80)*int_to_float((sc%16)*q)-half(p+82)*int_to_float(sc/16))
  end
  if t == 14
    let base = p+j/128*64
    let l = u(base+j%64)/pow4(2*(j/64%2))%16
    let h = u(p+128+j/128*32+j%32)/divisor%4
    return half(p+208)*int_to_float(sx(u(p+192+sub)))*int_to_float(l+16*h-32)
  end
  let k = j/32
  let a = u(p+4+k%4)
  let b = u(p+8+k%4)
  let c = u(p+12+k%4)
  let mut scale = a%64
  let mut low = b%64
  if k >= 4
    scale = c%16+16*(a/64)
    low = c/16+16*(b/64)
  end
  let q = u(p+16+j/64*32+j%32)/pow4(2*(k%2))%16
  return rounded(half(p)*int_to_float(scale*q)-half(p+2)*int_to_float(low))
end
fn dotrow(addr: Int,t: Int,n: Int,x: Int) -> Float effect[Io]
  let mut sum = 0.0
  let mut i = 0
  let mut p = addr
  while i < n
    let mut j = 0
    while j < span(t)
      sum = sum+lane(p,t,j)*val(x,i+j)
      j = j+1
    end
    i = i+span(t)
    p = p+size(t)
  end
  return sum
end
fn pow4(i: Int) -> Int effect[Pure]
  if i == 0
    return 1
  end
  if i == 1
    return 4
  end
  if i == 2
    return 16
  end
  return 64
end
# State words 1..15 are metadata, 32..71 are per-block KV counts.
fn eq(p: Int,n: Int,s: Str) -> Bool effect[Io]
  if n != str_len(s)
    return false
  end
  let mut i = 0
  while i < n
    if u(p+i) != str_byte(s,i)
      return false
    end
    i = i+1
  end
  return true
end
extern fn pool_open(n: Int) -> Int effect[Io] safety[Safe] c_symbol "pool_open"
extern fn pool_close() -> Int effect[Io] safety[Safe] c_symbol "pool_close"
extern fn pool_count() -> Int effect[Io] safety[Safe] c_symbol "pool_count"
extern fn pool_mul(w: Int,x: Int,y: Int,n: Int,r: Int,t: Int,s: Int) -> Int effect[Io] safety[Safe] c_symbol "pool_mul"
fn width(t: Int) -> Int effect[Pure]
  if t == 0 || t == 1 || t == 7
    return 1
  end
  if t == 2 || t == 3
    return 2
  end
  if t >= 4 && t <= 6
    return 4
  end
  if t >= 10 && t <= 12
    return 8
  end
  return 0
end
fn shape(p: Int,x: Int,y: Int,z: Int) -> Int effect[Io]
  let _ = wr(p,2,x)
  let _ = wr(p,3,y)
  let _ = wr(p,4,z)
  return 1
end
fn aligned(x: Int) -> Int effect[Pure]
  return (x+31)/32*32
end
fn root(x: Float) -> Float effect[Pure]
  let mut y = bits_to_f64(f64_to_bits(x)/2+2303591209400008704)
  let mut i = 0
  while i < 6
    y = (y+x/y)*0.5
    i = i+1
  end
  return y
end
fn exponential(x: Float) -> Float effect[Pure]
  if x < -60.0
    return 0.0
  end
  if x > 60.0
    return 114200738981568430000000000.0
  end
  let z = x/256.0
  let mut y = 1.0
  let mut i = 14
  while i > 0
    y = 1.0+y*z/int_to_float(i)
    i = i-1
  end
  i = 0
  while i < 8
    y = y*y
    i = i+1
  end
  return y
end
fn sigmoid(x: Float) -> Float effect[Pure]
  return 1.0/(1.0+exponential(0.0-x))
end
fn sine(x: Float) -> Float effect[Pure]
  let pi = 3.141592653589793
  let a = x-2.0*pi*int_to_float(float_to_int((x+pi)/(2.0*pi)))
  let mut s = a
  let mut term = a
  let mut i = 2
  while i <= 30
    term = (0.0-term)*a*a/int_to_float(i*(i+1))
    s = s+term
    i = i+2
  end
  return s
end
fn mul(a: Int,x: Int,y: Int,expert: Int) -> Int effect[Io]
  let n = rd(a,2)
  let rows = rd(a,3)
  let t = rd(a,1)
  let stride = n/span(t)*size(t)
  let base = rd(a,0)+stride*rows*expert
  assert pool_mul(base,x,y,n,rows,t,0) == 0
  return 0
end
fn add(x: Int,y: Int,n: Int,f: Float) -> Int effect[Io]
  let mut i = 0
  while i < n
    let _ = setf(x,i,val(x,i)+f*val(y,i))
    i = i+1
  end
  return 0
end
extern fn emit(fd: Int,p: Int,n: Int) -> Int effect[Io] safety[Safe] c_symbol "__write"
fn number(s: Str) -> Int effect[Pure]
  let b = utf8_bytes(s)
  if len(b) == 0 || len(b) > 6
    return -1
  end
  let mut z = 0
  let mut i = 0
  while i < len(b)
    if b[i] < 48 || b[i] > 57
      return -1
    end
    z = z*10+b[i]-48
    i = i+1
  end
  return z
end
fn l_field(p: Int,n: Int) -> Int effect[Io]
  if eq(p,n,"lfm2moe.block_count")
    return 1
  end
  if eq(p,n,"lfm2moe.context_length")
    return 2
  end
  if eq(p,n,"lfm2moe.embedding_length")
    return 3
  end
  if eq(p,n,"lfm2moe.feed_forward_length")
    return 4
  end
  if eq(p,n,"lfm2moe.attention.head_count")
    return 5
  end
  if eq(p,n,"lfm2moe.attention.head_count_kv")
    return 6
  end
  if eq(p,n,"lfm2moe.rope.freq_base")
    return 7
  end
  if eq(p,n,"lfm2moe.attention.layer_norm_rms_epsilon")
    return 8
  end
  if eq(p,n,"lfm2moe.expert_count")
    return 9
  end
  if eq(p,n,"lfm2moe.expert_used_count")
    return 10
  end
  if eq(p,n,"lfm2moe.expert_feed_forward_length")
    return 11
  end
  if eq(p,n,"lfm2moe.leading_dense_block_count")
    return 12
  end
  if eq(p,n,"lfm2moe.expert_gating_func")
    return 13
  end
  if eq(p,n,"lfm2moe.vocab_size")
    return 14
  end
  if eq(p,n,"lfm2moe.shortconv.l_cache")
    return 15
  end
  if eq(p,n,"general.architecture")
    return 16
  end
  if eq(p,n,"general.alignment")
    return 17
  end
  return 0
end
fn l_metadata(m: Int,p: Int,limit: Int) -> Int effect[Io]
  if p+12 > limit
    return 0
  end
  let n = le(p,8)
  if n < 1 || n > 1024 || p+12+n > limit
    return 0
  end
  let id = l_field(p+8,n)
  let t = le(p+8+n,4)
  let a = p+12+n
  if !note(m,p+8,n,t,a)
    return 0
  end
  if id > 0 && wr(m,80+id,1) != 0
    return 0
  end
  if id == 16 && t != 8 || id == 6 && t != 9
    return 0
  end
  if id > 0 && id != 6 && id != 16
    if a+4 > limit
      return 0
    end
    if id == 7 || id == 8
      if t != 6
        return 0
      end
    else
      if t != 4
        return 0
      end
    end
    let _ = wr(m,id,le(a,4))
    return a+4
  end
  let mut kind = t
  let mut count = 1
  let mut pos = a
  if t == 9
    if a+12 > limit
      return 0
    end
    kind = le(a,4)
    count = le(a+4,8)
    pos = a+12
    if count < 0 || count > 2000000
      return 0
    end
  end
  if id == 6
    if (kind != 4 && kind != 5) || count > 40 || pos+count*4 > limit
      return 0
    end
    let _ = wr(m,6,count)
    let mut i = 0
    while i < count
      let heads = le(pos+4*i,4)
      if kind == 5 && heads >= 2147483648
        return 0
      end
      let _ = wr(m,32+i,heads)
      i = i+1
    end
  end
  if kind == 8
    let mut i = 0
    while i < count
      if pos+8 > limit
        return 0
      end
      let k = le(pos,8)
      if k < 0 || k > limit-pos-8
        return 0
      end
      if id == 16 && !eq(pos+8,k,"lfm2moe")
        return 0
      end
      pos = pos+8+k
      i = i+1
    end
    return pos
  end
  if width(kind) == 0 || pos+width(kind)*count > limit
    return 0
  end
  return pos+width(kind)*count
end
fn l_tensor(m: Int,id: Int) -> Int effect[Pure]
  return m+1024+id*48
end
fn l_layer(m: Int,l: Int) -> Int effect[Pure]
  return l_tensor(m,2+l*19)
end
fn l_identify(p: Int,n: Int,layers: Int) -> Int effect[Io]
  if eq(p,n,"token_embd.weight")
    return 0
  end
  if eq(p,n,"token_embd_norm.weight")
    return 1
  end
  if n < 7 || !eq(p,4,"blk.")
    return -1
  end
  let mut i = 4
  let mut l = 0
  while i < n && u(p+i) >= 48 && u(p+i) <= 57 && i < 6
    l = 10*l+u(p+i)-48
    i = i+1
  end
  if i == 4 || (i == 6 && l < 10) || l >= layers || u(p+i) != 46
    return -1
  end
  let a = p+i+1
  let b = n-i-1
  if eq(a,b,"attn_norm.weight")
    return 2+l*19+0
  end
  if eq(a,b,"ffn_norm.weight")
    return 2+l*19+1
  end
  if eq(a,b,"ffn_down.weight")
    return 2+l*19+2
  end
  if eq(a,b,"ffn_gate.weight")
    return 2+l*19+3
  end
  if eq(a,b,"ffn_up.weight")
    return 2+l*19+4
  end
  if eq(a,b,"shortconv.conv.weight")
    return 2+l*19+5
  end
  if eq(a,b,"shortconv.in_proj.weight")
    return 2+l*19+6
  end
  if eq(a,b,"shortconv.out_proj.weight")
    return 2+l*19+7
  end
  if eq(a,b,"attn_q.weight")
    return 2+l*19+8
  end
  if eq(a,b,"attn_k.weight")
    return 2+l*19+9
  end
  if eq(a,b,"attn_v.weight")
    return 2+l*19+10
  end
  if eq(a,b,"attn_output.weight")
    return 2+l*19+11
  end
  if eq(a,b,"attn_q_norm.weight")
    return 2+l*19+12
  end
  if eq(a,b,"attn_k_norm.weight")
    return 2+l*19+13
  end
  if eq(a,b,"ffn_gate_inp.weight")
    return 2+l*19+14
  end
  if eq(a,b,"exp_probs_b.bias")
    return 2+l*19+15
  end
  if eq(a,b,"ffn_gate_exps.weight")
    return 2+l*19+16
  end
  if eq(a,b,"ffn_up_exps.weight")
    return 2+l*19+17
  end
  if eq(a,b,"ffn_down_exps.weight")
    return 2+l*19+18
  end
  return -1
end
fn l_profile(m: Int) -> Bool effect[Io]
  let l = rd(m,1)
  let mut i = 1
  while i <= 16
    if rd(m,80+i) != 1
      return false
    end
    i = i+1
  end
  if rd(m,97) == 1 && rd(m,17) != 32
    return false
  end
  if rd(m,6) != l || rd(m,8) != 925353388 || rd(m,10) != 4 || rd(m,12) != 2 || rd(m,13) != 2 || rd(m,15) != 3
    return false
  end
  let mut mask = 0
  i = 0
  while i < l
    let h = rd(m,32+i)
    if h != 0 && h != rd(m,5)/4
      return false
    end
    mask = mask*2
    if h > 0
      mask = mask+1
    end
    i = i+1
  end
  let base = fp(rd(m,7))
  if l == 24
    return mask == 2236964 && rd(m,2) == 128000 && rd(m,3) == 2048 && rd(m,4) == 7168 && rd(m,5) == 32 && rd(m,9) == 32 && rd(m,11) == 1792 && rd(m,14) == 128000 && base == 5000000.0
  end
  if l == 40
    return mask == 146601550370 && rd(m,2) == 131072 && rd(m,3) == 2048 && rd(m,4) == 11776 && rd(m,5) == 32 && rd(m,9) == 64 && rd(m,11) == 1536 && rd(m,14) == 128000 && base == 10000000.0
  end
  return l == 3 && mask == 1 && rd(m,2) == 16 && rd(m,3) == 256 && rd(m,4) == 32 && rd(m,5) == 8 && rd(m,9) == 6 && rd(m,11) == 32 && rd(m,14) == 32 && base == 10000.0
end
fn l_plan(m: Int) -> Int effect[Io]
  let d = rd(m,3)
  let h = d/rd(m,5)
  let f = rd(m,4)
  let e = rd(m,9)
  let w = rd(m,11)
  let _ = shape(l_tensor(m,0),d,rd(m,14),1)
  let _ = shape(l_tensor(m,1),d,1,1)
  let mut count = 2
  let mut i = 0
  while i < rd(m,1)
    let a = l_layer(m,i)
    let k = rd(m,32+i)*h
    let _ = shape(a,d,1,1)
    let _ = shape(a+48,d,1,1)
    count = count+2
    if i < 2
      let _ = shape(a+96,f,d,1)
      let _ = shape(a+144,d,f,1)
      let _ = shape(a+192,d,f,1)
      count = count+3
    else
      let _ = shape(a+672,d,e,1)
      let _ = shape(a+720,e,1,1)
      let _ = shape(a+768,d,w,e)
      let _ = shape(a+816,d,w,e)
      let _ = shape(a+864,w,d,e)
      count = count+5
    end
    if k == 0
      let _ = shape(a+240,3,d,1)
      let _ = shape(a+288,d,3*d,1)
      let _ = shape(a+336,d,d,1)
      count = count+3
    else
      let _ = shape(a+384,d,d,1)
      let _ = shape(a+432,d,k,1)
      let _ = shape(a+480,d,k,1)
      let _ = shape(a+528,d,d,1)
      let _ = shape(a+576,h,1,1)
      let _ = shape(a+624,h,1,1)
      count = count+6
    end
    i = i+1
  end
  return count
end
fn l_parse(m: Int,base: Int,n: Int) -> Bool effect[Io]
  if n < 24 || !eq(base,4,"GGUF") || le(base+4,4) != 3
    return false
  end
  let count = le(base+8,8)
  let meta = le(base+16,8)
  if count < 1 || count > 428 || meta < 16 || meta > 1024
    return false
  end
  let limit = base+n
  let mut p = base+24
  let mut i = 0
  while i < meta
    p = l_metadata(m,p,limit)
    if p == 0
      return false
    end
    i = i+1
  end
  if !l_profile(m) || l_plan(m) != count
    return false
  end
  let layers = rd(m,1)
  if layers == 24 && (n != 5155564768 || meta != 39) || layers == 40 && (n != 9535455392 || meta != 47)
    return false
  end
  i = 0
  let mut total = 0
  while i < count
    if p+12 > limit
      return false
    end
    let len0 = le(p,8)
    if len0 < 1 || len0 > 128 || p+12+len0 > limit
      return false
    end
    let id = l_identify(p+8,len0,layers)
    if id < 0
      return false
    end
    let a = l_tensor(m,id)
    let rank = le(p+8+len0,4)
    p = p+12+len0
    let x = rd(a,2)
    let y = rd(a,3)
    let z = rd(a,4)
    if x == 0 || rd(a,5) != 0 || rank < 1 || rank > 3 || p+8*rank+12 > limit
      return false
    end
    if le(p,8) != x || (rank > 1) != (y > 1) || (rank > 2) != (z > 1)
      return false
    end
    if rank > 1 && le(p+8,8) != y || rank > 2 && le(p+16,8) != z
      return false
    end
    p = p+8*rank
    let t = le(p,4)
    let off = le(p+4,8)
    if size(t) == 0 || x%span(t) != 0 || off < 0 || off > n || off%32 != 0 || (rank == 1 || x == 3) && t != 0
      return false
    end
    let bytes = aligned(x/span(t)*size(t)*y*z)
    if off+bytes > n
      return false
    end
    let mut j = 0
    while j < i
      let b = rd(m+40000,j)
      if off < rd(b,0)+rd(b,5) && rd(b,0) < off+bytes
        return false
      end
      j = j+1
    end
    let _ = wr(m+40000,i,a)
    let _ = wr(a,0,off)
    let _ = wr(a,1,t)
    let _ = wr(a,5,bytes)
    let _ = wr(m,100+t,rd(m,100+t)+1)
    total = total+bytes
    p = p+12
    i = i+1
  end
  if !pinned(m,count) || aligned(p-base)+total != n
    return false
  end
  if layers == 24 && (rd(m,100) != 123 || rd(m,114) != 15 || rd(m,112) != 118 || p-base != 8238549)
    return false
  end
  if layers == 40 && (rd(m,100) != 207 || rd(m,108) != 107 || rd(m,110) != 95 || rd(m,112) != 19 || p-base != 8251036)
    return false
  end
  i = 0
  while i < count
    let a = rd(m+40000,i)
    let _ = wr(a,0,rd(a,0)+base+aligned(p-base))
    i = i+1
  end
  return true
end
fn l_norm(a: Int,x: Int,y: Int) -> Int effect[Io]
  let n = rd(a,2)
  let mut sum = 0.0
  let mut i = 0
  while i < n
    let v = val(x,i)
    sum = sum+v*v
    i = i+1
  end
  let factor = 1.0/root(sum/int_to_float(n)+0.000009999999747378752)
  i = 0
  while i < n
    let _ = setf(y,i,val(x,i)*factor*lane(rd(a,0)+4*i,0,0))
    i = i+1
  end
  return 0
end
fn l_conv(a: Int,d: Int,state: Int,x: Int,z: Int,y: Int) -> Int effect[Io]
  let _ = mul(a+288,x,z,0)
  let w = rd(a+240,0)
  let mut i = 0
  while i < d
    let bx = val(z,i)*val(z,2*d+i)
    let tap = w+12*i
    let sum = lane(tap,0,0)*val(state,i)+lane(tap+4,0,0)*val(state,d+i)+lane(tap+8,0,0)*bx
    let _ = setf(state,i,val(state,d+i))
    let _ = setf(state,d+i,bx)
    let _ = setf(z,i,val(z,d+i)*sum)
    i = i+1
  end
  return mul(a+336,z,y,0)
end
fn l_rotate(x: Int,n: Int,pos: Int,base: Float) -> Int effect[Io]
  let mut f = 1.0/base
  let mut k = n/2
  while k > 1
    f = root(f)
    k = k/2
  end
  let mut angle = int_to_float(pos)
  let mut j = 0
  while j < n/2
    let c = sine(angle+1.5707963267948966)
    let s = sine(angle)
    let b = val(x,j+n/2)
    let a = val(x,j)
    let _ = setf(x,j,a*c-b*s)
    let _ = setf(x,j+n/2,a*s+b*c)
    angle = angle*f
    j = j+1
  end
  return 0
end
fn l_attention(m: Int,a: Int,kv: Int,state: Int,pos: Int,x: Int,z: Int,y: Int) -> Int effect[Io]
  let d = rd(m,3)
  let heads = rd(m,5)
  let h = d/heads
  let stride = 2*kv*h*8
  let base = fp(rd(m,7))
  let keys = state+pos*stride
  let result = z+d*8
  let scores = result+d*8
  let _ = mul(a+384,x,z,0)
  let _ = mul(a+432,x,keys,0)
  let _ = mul(a+480,x,keys+stride/2,0)
  let mut i = 0
  while i < kv
    let key = keys+i*h*8
    let _ = l_norm(a+624,key,key)
    let _ = l_rotate(key,h,pos,base)
    i = i+1
  end
  i = 0
  while i < heads
    let q = z+i*h*8
    let dst = result+i*h*8
    let _ = l_norm(a+576,q,q)
    let _ = l_rotate(q,h,pos,base)
    let bank = state+i/(heads/kv)*h*8
    let mut t = 0
    let mut mx = -1000000000.0
    while t <= pos
      let mut sum = 0.0
      let mut j = 0
      while j < h
        sum = sum+val(q,j)*val(bank+t*stride,j)
        j = j+1
      end
      let score = sum/root(int_to_float(h))
      if score > mx
        mx = score
      end
      let _ = setf(scores,t,score)
      t = t+1
    end
    let mut den = 0.0
    t = 0
    while t <= pos
      let w = exponential(val(scores,t)-mx)
      let _ = setf(scores,t,w)
      den = den+w
      t = t+1
    end
    let mut j = 0
    while j < h
      let mut sum = 0.0
      t = 0
      while t <= pos
        sum = sum+val(scores,t)*val(bank+t*stride+stride/2,j)
        t = t+1
      end
      let _ = setf(dst,j,sum/den)
      j = j+1
    end
    i = i+1
  end
  return mul(a+528,result,y,0)
end
fn l_swiglu(g: Int,up: Int,down: Int,x: Int,z: Int,y: Int,e: Int) -> Int effect[Io]
  let n = rd(g,3)
  let _ = mul(g,x,z,e)
  let _ = mul(up,x,z+8*n,e)
  let mut i = 0
  while i < n
    let v = val(z,i)
    let _ = setf(z,i,v*sigmoid(v)*val(z,i+n))
    i = i+1
  end
  return mul(down,z,y,e)
end
fn l_feed(a: Int,d: Int,dense: Bool,x: Int,z: Int,y: Int,res: Int) -> Int effect[Io]
  if dense
    let _ = l_swiglu(a+144,a+192,a+96,x,z,y,0)
    return add(res,y,d,1.0)
  end
  let n = rd(a+672,3)
  let _ = mul(a+672,x,z,0)
  let bias = rd(a+720,0)
  let mut i = 0
  while i < n
    let prob = sigmoid(val(z,i))
    let _ = setf(z,i,prob)
    let _ = setf(z,n+i,prob+lane(bias+i*4,0,0))
    i = i+1
  end
  let mut den = 0.0
  i = 0
  while i < 4
    let mut best = 0
    let mut j = 1
    while j < n
      if val(z,n+j) > val(z,n+best)
        best = j
      end
      j = j+1
    end
    let _ = setf(z,n+best,-1000000000.0)
    let _ = wr(z,2*n+i,best)
    den = den+val(z,best)
    i = i+1
  end
  assert den > 0.0
  i = 0
  while i < 4
    let e = rd(z,2*n+i)
    let _ = l_swiglu(a+768,a+816,a+864,x,z+8*(2*n+4),y,e)
    let _ = add(res,y,d,val(z,e)/den)
    i = i+1
  end
  return 0
end
fn l_state_size(m: Int,steps: Int) -> Int effect[Io]
  let mut total = 16
  let mut i = 0
  while i < rd(m,1)
    let k = rd(m,32+i)
    if k == 0
      total = total+16*rd(m,3)
    else
      total = total+16*k*(rd(m,3)/rd(m,5))*steps
    end
    i = i+1
  end
  return total
end
fn l_step(m: Int,state: Int,token: Int,tmp: Int) -> Int effect[Io]
  let d = rd(m,3)
  let pos = rd(state,0)
  let cap = rd(state,1)
  if pos >= cap || token < 0 || token >= rd(m,14)
    return -1
  end
  let a = l_tensor(m,0)
  let typ = rd(a,1)
  let p = rd(a,0)+token*(d/span(typ))*size(typ)
  let x = tmp+8*d
  let y = x+8*d
  let z = y+8*d
  let mut i = 0
  while i < d
    let _ = setf(tmp,i,lane(p+i/span(typ)*size(typ),typ,i%span(typ)))
    i = i+1
  end
  let mut cache = state+16
  i = 0
  while i < rd(m,1)
    let b = l_layer(m,i)
    let _ = l_norm(b,tmp,x)
    let k = rd(m,32+i)
    if k == 0
      let _ = l_conv(b,d,cache,x,z,y)
      cache = cache+16*d
    else
      let _ = l_attention(m,b,k,cache,pos,x,z,y)
      cache = cache+16*k*(d/rd(m,5))*cap
    end
    let _ = add(tmp,y,d,1.0)
    let _ = l_norm(b+48,tmp,x)
    let _ = l_feed(b,d,i < 2,x,z,y,tmp)
    i = i+1
  end
  assert cache == state+l_state_size(m,cap)
  let _ = l_norm(l_tensor(m,1),tmp,x)
  let _ = mul(a,x,z,0)
  let mut best = 0
  i = 0
  while i < rd(m,14)
    let v = val(z,i)
    if !(v > -1000000000.0 && v < 1000000000.0)
      return -1
    end
    if v > val(z,best)
      best = i
    end
    i = i+1
  end
  let _ = wr(state,0,pos+1)
  return best
end
fn g_field(p: Int,n: Int) -> Int effect[Io]
  if eq(p,n,"gemma4.block_count")
    return 1
  end
  if eq(p,n,"gemma4.context_length")
    return 2
  end
  if eq(p,n,"gemma4.embedding_length")
    return 3
  end
  if eq(p,n,"gemma4.feed_forward_length")
    return 4
  end
  if eq(p,n,"gemma4.attention.head_count")
    return 5
  end
  if eq(p,n,"gemma4.attention.head_count_kv")
    return 6
  end
  if eq(p,n,"gemma4.rope.freq_base")
    return 7
  end
  if eq(p,n,"gemma4.rope.freq_base_swa")
    return 8
  end
  if eq(p,n,"gemma4.attention.layer_norm_rms_epsilon")
    return 9
  end
  if eq(p,n,"gemma4.attention.key_length")
    return 10
  end
  if eq(p,n,"gemma4.attention.value_length")
    return 11
  end
  if eq(p,n,"gemma4.final_logit_softcapping")
    return 12
  end
  if eq(p,n,"gemma4.attention.sliding_window")
    return 13
  end
  if eq(p,n,"gemma4.attention.shared_kv_layers")
    return 14
  end
  if eq(p,n,"gemma4.embedding_length_per_layer_input")
    return 15
  end
  if eq(p,n,"gemma4.attention.sliding_window_pattern")
    return 16
  end
  if eq(p,n,"gemma4.attention.key_length_swa")
    return 17
  end
  if eq(p,n,"gemma4.attention.value_length_swa")
    return 18
  end
  if eq(p,n,"gemma4.rope.dimension_count")
    return 19
  end
  if eq(p,n,"gemma4.rope.dimension_count_swa")
    return 20
  end
  if eq(p,n,"general.architecture")
    return 21
  end
  if eq(p,n,"general.alignment")
    return 22
  end
  return 0
end
fn g_metadata(m: Int,p: Int,limit: Int) -> Int effect[Io]
  if p+12 > limit
    return 0
  end
  let n = le(p,8)
  if n < 1 || n > 1024 || p+12+n > limit
    return 0
  end
  let id = g_field(p+8,n)
  let t = le(p+8+n,4)
  let a = p+12+n
  if !note(m,p+8,n,t,a)
    return 0
  end
  if id > 0 && wr(m,80+id,1) != 0
    return 0
  end
  if id == 21 && t != 8 || id == 16 && t != 9
    return 0
  end
  if id > 0 && id != 16 && id != 21
    if a+4 > limit
      return 0
    end
    if id == 7 || id == 8 || id == 9 || id == 12
      if t != 6
        return 0
      end
    else
      if t != 4
        return 0
      end
    end
    let _ = wr(m,id,le(a,4))
    return a+4
  end
  let mut kind = t
  let mut count = 1
  let mut pos = a
  if t == 9
    if a+12 > limit
      return 0
    end
    kind = le(a,4)
    count = le(a+4,8)
    pos = a+12
    if count < 0 || count > 2000000
      return 0
    end
  end
  if id == 16
    if kind != 7 || count > 42 || pos+count > limit
      return 0
    end
    let _ = wr(m,16,count)
    let mut i = 0
    while i < count
      let _ = wr(m,32+i,u(pos+i))
      i = i+1
    end
  end
  if kind == 8
    let mut i = 0
    while i < count
      if pos+8 > limit
        return 0
      end
      let k = le(pos,8)
      if k < 0 || k > limit-pos-8
        return 0
      end
      if id == 21 && !eq(pos+8,k,"gemma4")
        return 0
      end
      pos = pos+8+k
      i = i+1
    end
    return pos
  end
  if width(kind) == 0 || pos+width(kind)*count > limit
    return 0
  end
  return pos+width(kind)*count
end
fn g_tensor(m: Int,id: Int) -> Int effect[Pure]
  return m+2048+id*48
end
fn g_layer(m: Int,l: Int) -> Int effect[Pure]
  return g_tensor(m,6+l*17)
end
fn g_identify(p: Int,n: Int,layers: Int) -> Int effect[Io]
  if eq(p,n,"output_norm.weight")
    return 0
  end
  if eq(p,n,"per_layer_model_proj.weight")
    return 1
  end
  if eq(p,n,"per_layer_proj_norm.weight")
    return 2
  end
  if eq(p,n,"per_layer_token_embd.weight")
    return 3
  end
  if eq(p,n,"rope_freqs.weight")
    return 4
  end
  if eq(p,n,"token_embd.weight")
    return 5
  end
  if n < 7 || !eq(p,4,"blk.")
    return -1
  end
  let mut i = 4
  let mut l = 0
  while i < n && u(p+i) >= 48 && u(p+i) <= 57 && i < 6
    l = 10*l+u(p+i)-48
    i = i+1
  end
  if i == 4 || (i == 6 && l < 10) || l >= layers || u(p+i) != 46
    return -1
  end
  let a = p+i+1
  let b = n-i-1
  if eq(a,b,"attn_k.weight")
    return 6+l*17+0
  end
  if eq(a,b,"attn_k_norm.weight")
    return 6+l*17+1
  end
  if eq(a,b,"attn_norm.weight")
    return 6+l*17+2
  end
  if eq(a,b,"attn_output.weight")
    return 6+l*17+3
  end
  if eq(a,b,"attn_q.weight")
    return 6+l*17+4
  end
  if eq(a,b,"attn_q_norm.weight")
    return 6+l*17+5
  end
  if eq(a,b,"attn_v.weight")
    return 6+l*17+6
  end
  if eq(a,b,"ffn_down.weight")
    return 6+l*17+7
  end
  if eq(a,b,"ffn_gate.weight")
    return 6+l*17+8
  end
  if eq(a,b,"ffn_norm.weight")
    return 6+l*17+9
  end
  if eq(a,b,"ffn_up.weight")
    return 6+l*17+10
  end
  if eq(a,b,"inp_gate.weight")
    return 6+l*17+11
  end
  if eq(a,b,"layer_output_scale.weight")
    return 6+l*17+12
  end
  if eq(a,b,"post_attention_norm.weight")
    return 6+l*17+13
  end
  if eq(a,b,"post_ffw_norm.weight")
    return 6+l*17+14
  end
  if eq(a,b,"post_norm.weight")
    return 6+l*17+15
  end
  if eq(a,b,"proj.weight")
    return 6+l*17+16
  end
  return -1
end
fn g_profile(m: Int) -> Bool effect[Io]
  let l = rd(m,1)
  let mut i = 1
  while i <= 21
    if rd(m,80+i) != 1
      return false
    end
    i = i+1
  end
  if rd(m,102) == 1 && rd(m,22) != 32
    return false
  end
  if rd(m,16) != l || rd(m,5) != 8 || rd(m,6) != 2 || fp(rd(m,7)) != 1000000.0 || fp(rd(m,8)) != 10000.0 || rd(m,9) != 897988541 || fp(rd(m,12)) != 30.0
    return false
  end
  if rd(m,10) != rd(m,11) || rd(m,10) != rd(m,19) || rd(m,17) != rd(m,18) || rd(m,17) != rd(m,20)
    return false
  end
  let mut period = 2
  if l == 42
    period = 6
  end
  i = 0
  while i < l
    let flag = rd(m,32+i)
    if flag > 1 || (flag == 0) != (i%period == period-1)
      return false
    end
    i = i+1
  end
  if l == 42
    let _ = wr(m,23,262144)
    return rd(m,2) == 65536 && rd(m,3) == 2560 && rd(m,4) == 10240 && rd(m,10) == 512 && rd(m,13) == 512 && rd(m,14) == 18 && rd(m,15) == 256 && rd(m,17) == 256
  end
  let _ = wr(m,23,32)
  return l == 4 && rd(m,2) == 16 && rd(m,3) == 256 && rd(m,4) == 256 && rd(m,10) == 64 && rd(m,13) == 3 && rd(m,14) == 2 && rd(m,15) == 32 && rd(m,17) == 32
end
fn g_hdim(m: Int,i: Int) -> Int effect[Io]
  if rd(m,32+i) == 1
    return rd(m,17)
  end
  return rd(m,10)
end
fn g_plan(m: Int) -> Int effect[Io]
  let d = rd(m,3)
  let f = rd(m,4)
  let p = rd(m,15)
  let l = rd(m,1)
  let v = rd(m,23)
  let _ = shape(g_tensor(m,0),d,1,1)
  let _ = shape(g_tensor(m,1),d,p*l,1)
  let _ = shape(g_tensor(m,2),p,1,1)
  let _ = shape(g_tensor(m,3),p*l,v,1)
  let _ = shape(g_tensor(m,4),rd(m,10)/2,1,1)
  let _ = shape(g_tensor(m,5),d,v,1)
  let mut i = 0
  while i < l
    let a = g_layer(m,i)
    let h = g_hdim(m,i)
    let _ = shape(a+0,d,2*h,1)
    let _ = shape(a+48,h,1,1)
    let _ = shape(a+96,d,1,1)
    let _ = shape(a+144,8*h,d,1)
    let _ = shape(a+192,d,8*h,1)
    let _ = shape(a+240,h,1,1)
    let _ = shape(a+288,d,2*h,1)
    let _ = shape(a+336,f,d,1)
    let _ = shape(a+384,d,f,1)
    let _ = shape(a+432,d,1,1)
    let _ = shape(a+480,d,f,1)
    let _ = shape(a+528,d,p,1)
    let _ = shape(a+576,1,1,1)
    let _ = shape(a+624,d,1,1)
    let _ = shape(a+672,d,1,1)
    let _ = shape(a+720,d,1,1)
    let _ = shape(a+768,p,d,1)
    i = i+1
  end
  return 6+17*l
end
fn g_parse(m: Int,base: Int,n: Int) -> Bool effect[Io]
  if n < 24 || !eq(base,4,"GGUF") || le(base+4,4) != 3
    return false
  end
  let count = le(base+8,8)
  let meta = le(base+16,8)
  if count < 1 || count > 720 || meta < 16 || meta > 1024
    return false
  end
  let limit = base+n
  let mut p = base+24
  let mut i = 0
  while i < meta
    p = g_metadata(m,p,limit)
    if p == 0
      return false
    end
    i = i+1
  end
  if !g_profile(m) || g_plan(m) != count
    return false
  end
  let layers = rd(m,1)
  if layers == 42 && (n != 6180446624 || meta != 46)
    return false
  end
  i = 0
  let mut total = 0
  while i < count
    if p+12 > limit
      return false
    end
    let len0 = le(p,8)
    if len0 < 1 || len0 > 128 || p+12+len0 > limit
      return false
    end
    let id = g_identify(p+8,len0,layers)
    if id < 0
      return false
    end
    let a = g_tensor(m,id)
    let rank = le(p+8+len0,4)
    p = p+12+len0
    let x = rd(a,2)
    let y = rd(a,3)
    let z = rd(a,4)
    if x == 0 || rd(a,5) != 0 || rank < 1 || rank > 3 || p+8*rank+12 > limit
      return false
    end
    if le(p,8) != x || (rank > 1) != (y > 1) || (rank > 2) != (z > 1)
      return false
    end
    if rank > 1 && le(p+8,8) != y || rank > 2 && le(p+16,8) != z
      return false
    end
    p = p+8*rank
    let t = le(p,4)
    let off = le(p+4,8)
    if size(t) == 0 || x%span(t) != 0 || off < 0 || off > n || off%32 != 0 || rank == 1 && t != 0
      return false
    end
    let bytes = aligned(x/span(t)*size(t)*y*z)
    if off+bytes > n
      return false
    end
    let mut j = 0
    while j < i
      let b = rd(m+40000,j)
      if off < rd(b,0)+rd(b,5) && rd(b,0) < off+bytes
        return false
      end
      j = j+1
    end
    let _ = wr(m+40000,i,a)
    let _ = wr(a,0,off)
    let _ = wr(a,1,t)
    let _ = wr(a,5,bytes)
    let _ = wr(m,140+t,rd(m,140+t)+1)
    total = total+bytes
    p = p+12
    i = i+1
  end
  if !pinned(m,count) || aligned(p-base)+total != n
    return false
  end
  if layers == 42 && (rd(m,140) != 339 || rd(m,170) != 1 || rd(m,148) != 2 || rd(m,152) != 336 || rd(m,154) != 42 || p-base != 15828035)
    return false
  end
  i = 0
  while i < count
    let a = rd(m+40000,i)
    let _ = wr(a,0,rd(a,0)+base+aligned(p-base))
    i = i+1
  end
  return true
end
fn g_norm(a: Int,x: Int,y: Int) -> Int effect[Io]
  let n = rd(a,2)
  let mut sum = 0.0
  let mut i = 0
  while i < n
    let v = val(x,i)
    sum = sum+v*v
    i = i+1
  end
  let factor = 1.0/root(sum/int_to_float(n)+0.0000009999999974752427)
  i = 0
  while i < n
    let _ = setf(y,i,val(x,i)*factor*lane(rd(a,0)+4*i,0,0))
    i = i+1
  end
  return 0
end
fn g_gelu(x: Float) -> Float effect[Pure]
  let a = 0.7978845608028654*(x+0.044715*x*x*x)
  return x*sigmoid(2.0*a)
end
fn g_scale(x: Int,n: Int,f: Float) -> Int effect[Io]
  let mut i = 0
  while i < n
    let _ = setf(x,i,val(x,i)*f)
    i = i+1
  end
  return 0
end
fn g_embed(a: Int,id: Int,x: Int,f: Float) -> Int effect[Io]
  let t = rd(a,1)
  let n = rd(a,2)
  let p = rd(a,0)+id*(n/span(t))*size(t)
  let mut j = 0
  while j < n
    let _ = setf(x,j,f*lane(p+j/span(t)*size(t),t,j%span(t)))
    j = j+1
  end
  return 0
end
fn g_rotate(m: Int,x: Int,n: Int,pos: Int,local: Bool) -> Int effect[Io]
  let mut base = fp(rd(m,7))
  if local
    base = fp(rd(m,8))
  end
  let mut ratio = 1.0/base
  let mut k = n/2
  while k > 1
    ratio = root(ratio)
    k = k/2
  end
  let mut angle = int_to_float(pos)
  let mut j = 0
  while j < n/2
    let mut phi = angle
    if !local
      let factor = lane(rd(g_tensor(m,4),0)+4*j,0,0)
      assert factor > 0.0
      phi = angle/factor
    end
    let c = sine(phi+1.5707963267948966)
    let s = sine(phi)
    let b = val(x,j+n/2)
    let a = val(x,j)
    let _ = setf(x,j,a*c-b*s)
    let _ = setf(x,j+n/2,a*s+b*c)
    angle = angle*ratio
    j = j+1
  end
  return 0
end
fn g_slots(m: Int,i: Int,cap: Int) -> Int effect[Io]
  if rd(m,32+i) == 1 && rd(m,13) < cap
    return rd(m,13)
  end
  return cap
end
fn g_source_layer(m: Int,i: Int) -> Int effect[Io]
  let first = rd(m,1)-rd(m,14)
  if i < first
    return i
  end
  let mut j = first-1
  while j >= 0
    if rd(m,32+i) == rd(m,32+j)
      return j
    end
    j = j-1
  end
  return -1
end
fn g_offset(m: Int,l: Int,cap: Int) -> Int effect[Io]
  let mut i = 0
  let mut size0 = 16
  while i < l
    size0 = size0+g_slots(m,i,cap)*32*g_hdim(m,i)
    i = i+1
  end
  return size0
end
fn g_state_size(m: Int,steps: Int) -> Int effect[Io]
  return g_offset(m,rd(m,1)-rd(m,14),steps)
end
fn g_attention(m: Int,l: Int,state: Int,x: Int,z: Int,y: Int) -> Int effect[Io]
  let a = g_layer(m,l)
  let pos = rd(state,0)
  let cap = rd(state,1)
  let own = g_source_layer(m,l)
  assert own >= 0 && own <= l && g_hdim(m,own) == g_hdim(m,l)
  let local = rd(m,32+l) == 1
  let bank = state+g_offset(m,own,cap)
  let count = g_slots(m,own,cap)
  let h = g_hdim(m,l)
  let stride = 32*h
  let keys = bank+pos%count*stride
  let result = z+8*h*8
  let scores = result+8*h*8
  let _ = mul(a+192,x,z,0)
  let mut i = 0
  if own == l
    let _ = mul(a,x,keys,0)
    let _ = mul(a+288,x,keys+stride/2,0)
    while i < 2
      let k = keys+i*h*8
      let _ = g_norm(a+48,k,k)
      let _ = g_rotate(m,k,h,pos,local)
      let v = k+stride/2
      let mut sum = 0.0
      let mut j = 0
      while j < h
        sum = sum+val(v,j)*val(v,j)
        j = j+1
      end
      let _ = g_scale(v,h,1.0/root(sum/int_to_float(h)+fp(rd(m,9))))
      i = i+1
    end
  end
  let mut start = 0
  if pos >= count
    start = pos+1-count
  end
  i = 0
  while i < 8
    let q = z+i*h*8
    let dst = result+i*h*8
    let _ = g_norm(a+240,q,q)
    let _ = g_rotate(m,q,h,pos,local)
    let group = bank+i/4*h*8
    let mut t = start
    let mut mx = -1000000000.0
    while t <= pos
      let mut sum = 0.0
      let mut j = 0
      let k = group+t%count*stride
      while j < h
        sum = sum+val(q,j)*val(k,j)
        j = j+1
      end
      if sum > mx
        mx = sum
      end
      let _ = setf(scores,t,sum)
      t = t+1
    end
    let mut den = 0.0
    t = start
    while t <= pos
      let w = exponential(val(scores,t)-mx)
      let _ = setf(scores,t,w)
      den = den+w
      t = t+1
    end
    let mut j = 0
    while j < h
      let mut sum = 0.0
      t = start
      while t <= pos
        sum = sum+val(scores,t)*val(group+t%count*stride+stride/2,j)
        t = t+1
      end
      let _ = setf(dst,j,sum/den)
      j = j+1
    end
    i = i+1
  end
  return mul(a+144,result,y,0)
end
fn g_step(m: Int,state: Int,token: Int,tmp: Int) -> Int effect[Io]
  let d = rd(m,3)
  let pos = rd(state,0)
  let cap = rd(state,1)
  if pos >= cap || token < 0 || token >= rd(m,23)
    return -1
  end
  let x = tmp+8*d
  let y = x+8*d
  let logits = y+8*d
  let ple = logits+8*rd(m,23)
  let p = rd(m,15)
  let n = p*rd(m,1)
  let proj = ple+8*n
  let z = proj+8*n
  let f = rd(m,4)
  let _ = g_embed(g_tensor(m,5),token,tmp,root(int_to_float(d)))
  let _ = g_embed(g_tensor(m,3),token,ple,root(int_to_float(p)))
  let _ = mul(g_tensor(m,1),tmp,proj,0)
  let _ = g_scale(proj,n,1.0/root(int_to_float(d)))
  let mut l = 0
  while l < rd(m,1)
    let a = g_layer(m,l)
    let _ = g_norm(a+96,tmp,x)
    let _ = g_attention(m,l,state,x,z,y)
    let _ = g_norm(a+624,y,x)
    let _ = add(tmp,x,d,1.0)
    let _ = g_norm(a+432,tmp,x)
    let _ = mul(a+384,x,z,0)
    let _ = mul(a+480,x,z+8*f,0)
    let mut j = 0
    while j < f
      let _ = setf(z,j,g_gelu(val(z,j))*val(z,j+f))
      j = j+1
    end
    let _ = mul(a+336,z,y,0)
    let _ = g_norm(a+672,y,x)
    let _ = add(tmp,x,d,1.0)
    let _ = g_norm(g_tensor(m,2),proj+8*l*p,x)
    let _ = mul(a+528,tmp,z,0)
    j = 0
    while j < p
      let mix = (val(x,j)+val(ple,l*p+j))*0.7071067811865476
      let _ = setf(z,j,g_gelu(val(z,j))*mix)
      j = j+1
    end
    let _ = mul(a+768,z,y,0)
    let _ = g_norm(a+720,y,x)
    let _ = add(tmp,x,d,1.0)
    let _ = g_scale(tmp,d,lane(rd(a+576,0),0,0))
    l = l+1
  end
  let _ = g_norm(g_tensor(m,0),tmp,x)
  let _ = mul(g_tensor(m,5),x,logits,0)
  let soft = fp(rd(m,12))
  let mut best = 0
  let mut i = 0
  while i < rd(m,23)
    let raw = val(logits,i)
    if !(raw > -1000000000.0 && raw < 1000000000.0)
      return -1
    end
    let e = exponential(2.0*raw/soft)
    let v = soft*(e-1.0)/(e+1.0)
    let _ = setf(logits,i,v)
    if v > val(logits,best)
      best = i
    end
    i = i+1
  end
  let _ = wr(state,0,pos+1)
  return best
end

