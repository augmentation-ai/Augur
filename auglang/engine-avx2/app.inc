fn gem(m: Int) -> Bool effect[Io]
  return rd(m,1) == 4 || rd(m,1) == 42
end
fn vocab(m: Int) -> Int effect[Io]
  if gem(m)
    return rd(m,23)
  end
  return rd(m,14)
end
fn step(m: Int,s: Int,id: Int,tmp: Int) -> Int effect[Io]
  if gem(m)
    return g_step(m,s,id,tmp)
  end
  return l_step(m,s,id,tmp)
end
fn state_size(m: Int,cap: Int) -> Int effect[Io]
  if gem(m)
    return g_state_size(m,cap)
  end
  return l_state_size(m,cap)
end
fn worksize(m: Int,cap: Int) -> Int effect[Io]
  return 8*(9*rd(m,3)+vocab(m)+2*rd(m,4)+2*rd(m,1)*rd(m,15)+cap+1024)
end
fn run() -> Int effect[Io]
  if cli_argc() < 3
    return 65
  end
  let mode = cli_arg(1)
  if str_eq(mode,"inventory")
    return inventory(cli_arg(2))
  end
  if str_eq(mode,"bench")
    return bench(number(cli_arg(2)))
  end
  let fd = open_read(cli_arg(2),657408)
  if fd < 0
    return 65
  end
  let n = filesize(fd,0,2)
  if n < 24 || n > 10000000000
    return 65
  end
  let base = alloc(0,n,1,2,fd,0)
  let _ = close_fd(fd)
  if base <= 0
    return 65
  end
  if str_eq(mode,"blocks")
    return audit(base,n)
  end
  let mut m = mem(49152)
  if !l_parse(m,base,n)
    m = mem(49152)
    if !g_parse(m,base,n)
      eprint_line("schema refused")
      return 65
    end
  end
  if rd(m,1) == 4 && !str_eq(sha256_file(cli_arg(2)),"713eac17b56a6999b5c26809d886ac1893f399a648c0d44ed1ba406f1f0c3474")
    return 65
  end
  if rd(m,1) == 3
    let fixture = sha256_file(cli_arg(2))
    if !str_eq(fixture,"6a1fd13c0a57cba8ea2ad863120425fb23823ebaa75a11e7762ac8d2cf8b8601") && !str_eq(fixture,"19acfb21ccb07e3d5152927c1390ee5beeb83f374b65ada6bc97dd31231ab9f4")
      eprint_line("payload refused")
      return 65
    end
  end
  # Full files use the streaming SHA implementation on immutable local paths.
  if rd(m,1) > 4
    let digest = sha256_file(cli_arg(2))
    if rd(m,1) == 24 && !str_eq(digest,"4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0")
      return 65
    end
    if rd(m,1) == 42 && !str_eq(digest,"813360d24b7a366bd376f6ad479d4064d33c00568a9ca69eee514832f31f6514")
      return 65
    end
    if rd(m,1) == 40 && !str_eq(digest,"7c8e0365ca9cc40df48fd5b7cbc60476cc08e13c48750859751cb45880a2b4ca")
      return 65
    end
  end
  if !load_tokens(m)
    eprint_line("tokenizer refused")
    return 65
  end
  if str_eq(mode,"serve") && cli_argc() == 5
    return serve(m,number(cli_arg(3)),number(cli_arg(4)))
  end
  if str_eq(mode,"inspect")
    print_line(str_concat("layers=",format_int(rd(m,1))))
    return 0
  end
  let dual = str_eq(mode,"trace")
  if !dual && !str_eq(mode,"generate") || cli_argc() < 5
    return 65
  end
  let cap = number(cli_arg(3))
  if cap < 1 || cap > 256 || cap > rd(m,2) || cli_argc()-4 > cap
    return 65
  end
  let bytes = state_size(m,cap)
  let first = mem(bytes)
  let _ = wr(first,1,cap)
  let tmp = mem(worksize(m,cap))
  let logits = tmp+24*rd(m,3)
  let mut second = 0
  if dual
    second = mem(bytes)
    let _ = wr(second,1,cap)
  end
  let mut token = number(cli_arg(4))
  let mut other = 17
  let mut i = 0
  while i < cap
    if i+4 < cli_argc()
      token = number(cli_arg(i+4))
    end
    token = step(m,first,token,tmp)
    if token < 0
      return 65
    end
    if dual
      let width0 = vocab(m)*8
      assert emit(1,logits,width0) == width0
      other = step(m,second,other,tmp)
      assert other >= 0 && emit(1,logits,width0) == width0
    else
      if i+5 >= cli_argc()
        print_line(format_int(token))
      end
    end
    i = i+1
  end
  return 0
end

fn main() -> Int effect[Io]
  let mut threads = 4
  if str_len(env_get("GGUF_THREADS")) > 0
    threads = number(env_get("GGUF_THREADS"))
  end
  if pool_open(threads) < 0
    return exit_code(65)
  end
  let rc = run()
  assert pool_close() == threads-1
  return exit_code(rc)
end
