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
  assert n > 0 && n <= 128000000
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
# Stable full softmax. Range-reduced series on [0,ln 2].
fn expneg(x: Float) -> Float effect[Pure]
  if x < -746.0
    return 0.0
  end
  let mut t = x
  let mut scale = 1.0
  while t < -0.6931471805599453
    scale = scale*0.5
    t = t+0.6931471805599453
  end
  let mut v = 1.0
  let mut k = 18
  while k > 0
    v = 1.0+t*v/int_to_float(k)
    k = k-1
  end
  return scale*v
end
fn lnpos(x: Float) -> Float effect[Pure]
  let mut t = x
  let mut s = 0.0
  while t>=2.0
    t = t*0.5
    s = s+0.6931471805599453
  end
  let q = (t-1.0)/(t+1.0)
  let mut u = q
  let mut k = 1
  while k<=39
    s = s+2.0*u/int_to_float(k)
    u = u*q*q
    k = k+2
  end
  return s
end
fn f32(x: Float) -> Int effect[Pure]
  if x==0.0
    return 0
  end
  let mut v = x
  let mut sign = 0
  if x<0.0
    v = 0.0-x
    sign = 2147483648
  end
  let b = f64_to_bits(v)
  let high = b/536870912
  return sign+high-7516192768+(b%536870912+268435455+high%2)/536870912
end
fn unpack(x: Int) -> Float effect[Pure]
  let m = x & 2147483647
  if m==0
    return 0.0
  end
  let v = bits_to_f64((m+7516192768)*536870912)
  if (x & 2147483648)!=0
    return 0.0-v
  end
  return v
end
fn dot(a: Int,b: Int) -> Float effect[Io]
  let mut s = 0.0
  let mut i = 0
  while i<2560
    s = s+val(a,i)*val(b,i)
    i = i+1
  end
  return s
end
fn axpy(dst: Int,x: Int,f: Float) -> Int effect[Io]
  let mut i = 0
  while i<2560
    let _ = save(dst,i,val(dst,i)+f*val(x,i))
    i = i+1
  end
  return 0
end
# Dual rows by elimination on the training-only Gram matrix.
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
fn init(h: Int,n: Int,w: Int,start: Int) -> Int effect[Io]
  let g = mem(2048)
  let mut i = 0
  while i<n
    let mut j = 0
    while j<n
      let _ = save(g,i*32+j,dot(h+i*20480,h+j*20480))
      j = j+1
    end
    let _ = save(g,i*32+16+i,1.0)
    i = i+1
  end
  i = 0
  while i<n
    let d = val(g,32*i+i)
    assert d>0.000001
    let mut k = 0
    while k<32
      let _ = save(g,32*i+k,val(g,32*i+k)/d)
      k = k+1
    end
    let mut j = 0
    while j<n
      if j!=i
        let a = val(g,32*j+i)
        k = 0
        while k<32
          let _ = save(g,32*j+k,val(g,32*j+k)-a*val(g,32*i+k))
          k = k+1
        end
      end
      j = j+1
    end
    i = i+1
  end
  let mut r = 0
  while r<4
    i = start
    while i<n
      let mut sign = 1.0
      if pop(r & (i-start))%2==1
        sign = -1.0
      end
      let mut j = 0
      while j<n
        let _ = axpy(w+r*20480,h+j*20480,2.0*sign*val(g,32*i+16+j))
        j = j+1
      end
      i = i+1
    end
    r = r+1
  end
  return release(g,2048)
end
fn adapt(w: Int,h: Int,y: Int,z: Int) -> Int effect[Io]
  let mut j = 0
  while j<2560
    let _ = save(y,j,val(h,j))
    j = j+1
  end
  let mut r = 0
  while r<16
    let v = dot(w+r*20480,h)
    let _ = save(z,r,v)
    let _ = axpy(y,w+327680+r*20480,v)
    r = r+1
  end
  return 0
end
fn label(j: Int) -> Int effect[Pure]
  if j==9
    return 19729
  end
  if j==10
    return 21256
  end
  if j==11
    return 3198
  end
  if j==12
    return 1671
  end
  if j==13
    return 3861
  end
  if j==14
    return 2202
  end
  if j==0
    return 27317
  end
  if j==1
    return 15387
  end
  if j==2
    return 324
  end
  if j==3
    return 12366
  end
  if j==4 || j==7
    return 220
  end
  if j==5
    return 19
  end
  if j==6
    return 720
  end
  return 471
end
fn fullscore(base: Int,y: Int,target: Int,buf: Int,grad: Int) -> Int effect[Io]
  let mut best = 0
  let mut peak = -100000000.0
  let mut i = 0
  assert dispatch(3,base,y,buf,128256,2560)==0
  while i<128256
    let score = val(buf,i)
    if score>peak
      peak = score
      best = i
    end
    i = i+1
  end
  let gap = peak-val(buf,target)
  let mut den = 0.0
  i = 0
  while i<128256
    let e = expneg(val(buf,i)-peak)
    den = den+e
    let _ = save(buf,i,e)
    i = i+1
  end
  let _ = save(buf,128256,lnpos(den)+gap)
  let _ = save(buf,128257,gap)
  if grad!=0
    let tmp = mem(20480)
    i = 0
    while i<128256
      let mut d = val(buf,i)/den
      if i==target
        d = d-1.0
      end
      let row = base+i*5120
      let mut j = 0
      while j<2560
        let _ = save(tmp,j,val(tmp,j)+d*bf(row+2*j))
        j = j+1
      end
      i = i+1
    end
    let _ = axpy(grad,tmp,1.0)
    let _ = release(tmp,20480)
  end
  return best
end
fn pack(w: Int,b: Int) -> Int effect[Io]
  let mut i = 0
  while i<81920
    let x = val(w,i)
    assert x> -1000.0 && x<1000.0
    let u = f32(x)
    let _ = wordput(b+4*i,u,0)
    let _ = save(w,i,unpack(u))
    i = i+1
  end
  return 0
end
fn loadvec(path: Str,p: Int,n: Int) -> Int effect[Io]
  let fd = open_read(path,657408)
  let _ = need(fd>=0 && filesize(fd,0,2)==n)
  let a = alloc(0,n,1,2,fd,0)
  let _ = close_fd(fd)
  let _ = need(a>0)
  let mut i = 0
  while i<n
    let _ = put(p+i,get(a+i,0),0)
    i = i+8
  end
  return release(a,n)
end
fn hidden() -> Int effect[Io]
  let h = mem(20480*15)
  let mut i = 0
  while i<15
    let _ = loadvec(cat("h",num(i)),h+i*20480,20480)
    i = i+1
  end
  return h
end
fn digest(s: Str) -> Str effect[Pure]
  return sha256_bytes(utf8_bytes(s))
end
fn eq(a: Str,b: Str) -> Bool effect[Pure]
  return str_eq(a,b)
end
fn basepin() -> Str effect[Pure]
  return "8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b"
end
fn read_local(file: Str) -> Str effect[Io]
  let st = fs_lstat(file)
  if st[0] != 1 || st[3] != 1 || st[6] != 1 || st[2] > 65536
    return ""
  end
  return str_from_bytes(fs_read_bytes(file))
end

fn slotwrite(file: Str, data: Str) -> Bool effect[Io]
  return str_len(data) > 0 && fs_write_atomic(file,utf8_bytes(data))
end

fn leaf(dir: Str, name: Str) -> Str effect[Io]
  let path = str_concat(dir,str_concat("/",name))
  let st = fs_lstat(path)
  if st[0] != 1 || st[3] != 1 || st[6] != 1 || st[2] <= 0 || st[2] > 1048576
    return ""
  end
  return digest(str_concat("leaf/",str_concat(name,str_concat("/",sha256_file(path)))))
end

fn node(a: Str,b: Str) -> Str effect[Pure]
  if str_len(a) != 64 || str_len(b) != 64
    return ""
  end
  return digest(str_concat("node/",str_concat(a,b)))
end

fn rootof(dir: Str) -> Str effect[Io]
  let x = node(leaf(dir,"weights"),leaf(dir,"parent"))
  let y = node(leaf(dir,"base"),leaf(dir,"batch"))
  return node(x,y)
end
fn valid(dir: Str,pin: Str) -> Bool effect[Io]
  return str_len(pin) == 64 && eq(rootof(dir),pin) && eq(read_local(cat(dir,"/manifest")),pin) && eq(read_local(cat(dir,"/base")),basepin())
end
fn pointer(dir: Str,pin: Str) -> Str effect[Pure]
  return cat(dir,cat("/",pin))
end
fn current(dir: Str,pin: Str) -> Bool effect[Io]
  return valid(dir,pin) && eq(read_local("active"),pointer(dir,pin))
end
fn stage(dir: Str,path: Str,parent: Str,tag: Str) -> Str effect[Io]
  let raw = fs_read_bytes(path)
  assert len(raw)==327680
  assert fs_write_atomic(cat(dir,"/weights"),raw)
  assert slotwrite(cat(dir,"/base"),basepin())
  assert slotwrite(cat(dir,"/batch"),digest(cat(tag,sha256_file("hidden.sha"))))
  assert slotwrite(cat(dir,"/parent"),parent)
  let pin = rootof(dir)
  assert str_len(pin)==64 && slotwrite(cat(dir,"/manifest"),pin)
  assert valid(dir,pin)
  return pin
end
fn readback(dir: Str,pin: Str) -> Int effect[Io]
  let _ = need(valid(dir,pin))
  let p = mem(327680)
  let _ = loadvec(cat(dir,"/weights"),p,327680)
  let w = mem(655360)
  let mut i = 0
  while i<81920
    let _ = save(w,i,unpack(wordget(p+4*i,0)))
    i = i+1
  end
  let _ = release(p,327680)
  return w
end
fn gate(before: Int,after: Int,old: Int,newcount: Int,held: Int,retained: Int,goal: Int) -> Bool effect[Pure]
  return before>after && after>=0 && old>=0 && newcount>old && newcount==goal && (goal==1 || goal==3) && held==6 && retained>=held && retained<=6
end
fn indexof(j: Int) -> Int effect[Pure]
  if j<3
    return j
  end
  if j<9
    return j+6
  end
  return 3
end
fn fit(base: Int,h: Int,w: Int,ep: Int,buf: Int) -> Int effect[Io]
  let start = 3*(ep-1)
  let first = 4*(ep-1)
  let mut n = start+3
  if ep==4
    n = 10
  end
  let rows = mem(204800)
  let mut j = 0
  while j<n
    let _ = axpy(rows+j*20480,h+indexof(j)*20480,1.0)
    j = j+1
  end
  let _ = init(rows,n,w+first*20480,start)
  let mut seed = 193+ep
  let mut i = first*2560
  while i<(first+4)*2560
    seed = seed*48271%2147483647
    let _ = save(w,i,val(w,i)+int_to_float(seed%2001-1000)*0.00000001)
    seed = seed*48271%2147483647
    let _ = save(w,i+40960,int_to_float(seed%2001-1000)*0.00000001)
    i = i+1
  end
  let initial = mem(327680)
  let _ = pack(w,initial)
  let dw = mem(655360)
  let y = mem(20480)
  let z = mem(128)
  j = start
  while j<n
    let x = rows+j*20480
    let _ = adapt(w,x,y,z)
    let g = mem(20480)
    let mut t = label(indexof(j))
    if ep==4
      t = label(1)
    end
    let top = fullscore(base,y,t,buf,g)
    let _ = log("fit_top=",top)
    let _ = log("fit_label=",t)
    let _ = log("gap_e6=",float_to_int(val(buf,128257)*1000000.0))
    let _ = log("gnorm2_e6=",float_to_int(dot(g,g)*1000000.0))
    let mut r = first
    while r<first+4
      let _ = axpy(dw+327680+r*20480,g,val(z,r))
      let _ = axpy(dw+r*20480,x,dot(w+327680+r*20480,g))
      r = r+1
    end
    j = j+1
  end
  let mut r = first
  while r<first+4
    let _ = axpy(w+r*20480,dw+r*20480,-0.0001)
    let _ = axpy(w+327680+r*20480,dw+327680+r*20480,-0.0008)
    r = r+1
  end
  let p = mem(327680)
  let _ = pack(w,p)
  let mut ca = 0
  let mut cb = 0
  i = 0
  while i<40960
    if wordget(initial+4*i,0)!=wordget(p+4*i,0)
      assert i/2560>=first && i/2560<first+4
      ca = ca+1
    end
    if wordget(initial+163840+4*i,0)!=wordget(p+163840+4*i,0)
      assert i/2560>=first && i/2560<first+4
      cb = cb+1
    end
    i = i+1
  end
  let _ = log("changed_A=",ca)
  let _ = log("changed_B=",cb)
  assert ca>0 && cb>0
  return p
end
fn slotname(ep: Int) -> Str effect[Pure]
  if ep%2==0
    return "A"
  end
  return "B"
end
fn evaluate(base: Int,h: Int,w: Int,buf: Int,ep: Int,stats: Int) -> Int effect[Io]
  let y = mem(20480)
  let z = mem(128)
  let mut i = 0
  let mut old = 0
  let mut controls = 0
  let mut hits = 0
  let mut loss = 0.0
  let mut goal = 3
  if ep==4
    goal = 1
  end
  while i<15
    let mut group = 0
    if i<3
      group = 1
    else if i>=9
      group = 2+(i-9)/3
    end
    if group<=ep
      let _ = adapt(w,h+i*20480,y,z)
      let mut target = label(i)
      if ep==4 && i==3
        target = label(1)
      end
      let top = fullscore(base,y,target,buf,0)
      let _ = log(cat("top",cat(num(i),"=")),top)
      if group==0 && top==label(i)
        controls = controls+1
      end
      if group>0 && group<ep && top==label(i)
        old = old+1
      end
      if group==ep || (ep==4 && i==3)
        loss = loss+val(buf,128256)
        if top==target
          hits = hits+1
        end
      end
    end
    i = i+1
  end
  let mean = float_to_int(loss*1000000000.0/int_to_float(goal))
  let _ = log("objective_ce_e9=",mean)
  let _ = log("new_hits=",hits)
  let _ = log("prior_hits=",old)
  let _ = log("control_hits=",controls)
  let _ = put(stats,mean,0)
  let _ = put(stats+8,hits,0)
  let _ = put(stats+16,old,0)
  let _ = put(stats+24,controls,0)
  return 0
end
fn admission(pre: Int,post: Int,ep: Int) -> Bool effect[Io]
  let mut goal = 3
  if ep==4
    goal = 1
  end
  return get(pre+16,0)==3*(ep-1) && get(post+16,0)==get(pre+16,0) && gate(get(pre,0),get(post,0),get(pre+8,0),get(post+8,0),get(pre+24,0),get(post+24,0),goal)
end
# Only the private evaluation cursor visits an unapproved slot.
fn rollback(dir: Str,pin: Str,prev: Str,parent: Str) -> Bool effect[Io]
  if !eq(read_local("trial"),pointer(dir,pin)) || !valid(dir,pin) || !eq(read_local(cat(dir,"/parent")),parent) || !current(prev,parent)
    return false
  end
  return slotwrite("trial",pointer(prev,parent))
end
fn episode(base: Int,h: Int,buf: Int,ep: Int,parent: Str) -> Str effect[Io]
  let prev = slotname(ep-1)
  let dir = slotname(ep)
  let _ = log("episode=",ep)
  let _ = need(current(prev,parent) && eq(read_local("trial"),pointer(prev,parent)))
  let activehash = sha256_file("active")
  let priorhash = sha256_file(cat(prev,"/weights"))
  print_line(cat("parent=",parent))
  print_line("before")
  let t0 = clock_monotonic_ns()
  let w = readback(prev,parent)
  let pre = mem(32)
  let _ = evaluate(base,h,w,buf,ep,pre)
  let _ = log("before_ns=",clock_monotonic_ns()-t0)
  let start = clock_monotonic_ns()
  let p = fit(base,h,w,ep,buf)
  let _ = log("train_ns=",clock_monotonic_ns()-start)
  let artifact = cat("candidate",num(ep))
  assert fs_write_atomic(artifact,readspan(p,327680))
  let pin = stage(dir,artifact,parent,cat("episode/",num(ep)))
  print_line(cat("candidate_root=",pin))
  assert slotwrite("trial",pointer(dir,pin))
  print_line("after")
  let tg = clock_monotonic_ns()
  let staged = readback(dir,pin)
  let mut i = 0
  while i<81920
    assert get(staged+8*i,0)==get(w+8*i,0)
    i = i+1
  end
  let post = mem(32)
  let _ = evaluate(base,h,staged,buf,ep,post)
  let pass = admission(pre,post,ep)
  let _ = need(current(prev,parent) && valid(dir,pin) && eq(read_local(cat(dir,"/parent")),parent))
  if pass
    assert slotwrite("active",pointer(dir,pin))
    assert current(dir,pin)
  else
    assert rollback(dir,pin,prev,parent)
    assert eq(activehash,sha256_file("active")) && eq(activehash,sha256_file("trial")) && eq(priorhash,sha256_file(cat(prev,"/weights")))
  end
  let _ = log("gate_ns=",clock_monotonic_ns()-tg)
  if pass
    print_line("PROMOTE")
    assert ep<4
    return pin
  end
  print_line(cat("REJECT restored=",sha256_file("active")))
  assert ep==4 && get(post+8,0)==1 && get(post+24,0)<6 && get(post+16,0)==9
  return parent
end
fn main() -> Int effect[Io]
  assert eq(env_get("AUG_READONLY_GATE"),"1")
  if cli_argc()==4 && eq(cli_arg(1),"audit")
    if current("B",cli_arg(2)) && valid("A",cli_arg(3)) && eq(read_local("A/parent"),cli_arg(2)) && eq(read_local("trial"),read_local("active"))
      return exit_code(0)
    end
    return exit_code(65)
  end
  if cli_argc()!=2 || fs_lstat("active")[0]==1 || fs_lstat("trial")[0]==1 || fs_lstat("A")[4]!=1 || fs_lstat("B")[4]!=1 || str_len(fs_list_dir("A"))!=0 || str_len(fs_list_dir("B"))!=0
    return exit_code(65)
  end
  let _ = need(eq(sha256_file("hidden.sha"),"d23dc931567cb6110d599aa88364e56976b4de025dfdb041667542b8a34a0402"))
  let base = loadmodel(cli_arg(1),mem(16384))
  let h = hidden()
  let mut hashes = ""
  let mut i = 0
  while i<15
    hashes = cat(hashes,cat(sha256_bytes(readspan(h+i*20480,20480)),cat("  h",cat(num(i),"\n"))))
    i = i+1
  end
  let _ = need(eq(hashes,read_local("hidden.sha")))
  let buf = mem(1100000)
  let _ = startpool()
  assert fs_write_atomic("zero",readspan(mem(327680),327680))
  let a = stage("A","zero",basepin(),"baseline")
  assert slotwrite("active",pointer("A",a)) && slotwrite("trial",pointer("A",a))
  let one = episode(base,h,buf,1,a)
  let two = episode(base,h,buf,2,one)
  let three = episode(base,h,buf,3,two)
  let finalpin = episode(base,h,buf,4,three)
  assert eq(three,finalpin) && current("B",three)
  let _ = log("VmHWM_KiB=",rss())
  let _ = pool(0)
  return exit_code(0)
end
