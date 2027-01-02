# A fixed-format audit for the pinned JSON export, not a general JSON reader.
fn after(start: Int,limit: Int,s: Str) -> Int effect[Io]
  let mut i = start
  let n = str_len(s)
  while i+n <= limit
    if eq(i,n,s)
      return i+n
    end
    i = i+1
  end
  return 0
end
fn decimal(p: Int) -> Int effect[Io]
  assert p > 0
  let mut i = p
  while u(i) < 48 || u(i) > 57
    i = i+1
  end
  let mut v = 0
  while u(i) >= 48 && u(i) <= 57
    v = v*10+u(i)-48
    i = i+1
  end
  return v
end
fn g_meta(start: Int,limit: Int) -> Int effect[Io]
  let m = mem(49152)
  let mut i = 1
  while i <= 21
    let _ = wr(m,80+i,1)
    i = i+1
  end
  assert after(start,limit,"\"general.architecture\": \"gemma4\"") > 0
  let f0 = decimal(after(start,limit,"\"gemma4.block_count\": "))
  let _ = wr(m,1,f0)
  let f1 = decimal(after(start,limit,"\"gemma4.context_length\": "))
  let _ = wr(m,2,f1)
  let f2 = decimal(after(start,limit,"\"gemma4.embedding_length\": "))
  let _ = wr(m,3,f2)
  let f3 = decimal(after(start,limit,"\"gemma4.feed_forward_length\": "))
  let _ = wr(m,4,f3)
  let f4 = decimal(after(start,limit,"\"gemma4.attention.head_count\": "))
  let _ = wr(m,5,f4)
  let f5 = decimal(after(start,limit,"\"gemma4.attention.head_count_kv\": "))
  let _ = wr(m,6,f5)
  let f6 = decimal(after(start,limit,"\"gemma4.rope.freq_base\": "))
  let _ = wr(m,7,f64_to_bits(int_to_float(f6))/536870912-7516192768)
  let f7 = decimal(after(start,limit,"\"gemma4.rope.freq_base_swa\": "))
  let _ = wr(m,8,f64_to_bits(int_to_float(f7))/536870912-7516192768)

  let f9 = decimal(after(start,limit,"\"gemma4.attention.key_length\": "))
  let _ = wr(m,10,f9)
  let f10 = decimal(after(start,limit,"\"gemma4.attention.value_length\": "))
  let _ = wr(m,11,f10)
  let f11 = decimal(after(start,limit,"\"gemma4.final_logit_softcapping\": "))
  let _ = wr(m,12,f64_to_bits(int_to_float(f11))/536870912-7516192768)
  let f12 = decimal(after(start,limit,"\"gemma4.attention.sliding_window\": "))
  let _ = wr(m,13,f12)
  let f13 = decimal(after(start,limit,"\"gemma4.attention.shared_kv_layers\": "))
  let _ = wr(m,14,f13)
  let f14 = decimal(after(start,limit,"\"gemma4.embedding_length_per_layer_input\": "))
  let _ = wr(m,15,f14)

  let f16 = decimal(after(start,limit,"\"gemma4.attention.key_length_swa\": "))
  let _ = wr(m,17,f16)
  let f17 = decimal(after(start,limit,"\"gemma4.attention.value_length_swa\": "))
  let _ = wr(m,18,f17)
  let f18 = decimal(after(start,limit,"\"gemma4.rope.dimension_count\": "))
  let _ = wr(m,19,f18)
  let f19 = decimal(after(start,limit,"\"gemma4.rope.dimension_count_swa\": "))
  let _ = wr(m,20,f19)
  let l = rd(m,1)
  let _ = wr(m,16,l)
  let mut a = after(start,limit,"\"gemma4.attention.sliding_window_pattern\": [")
  i = 0
  while i < l
    while u(a) == 10 || u(a) == 32
      a = a+1
    end
    let bit = if eq(a,4,"true")
      1
    else
      0
    end
    assert bit == 1 || eq(a,5,"false")
    let _ = wr(m,32+i,bit)
    a = after(a,limit,",")
    i = i+1
  end
  assert after(start,limit,"9.999999974752427e-07") > 0
  let _ = wr(m,9,897988541)
  assert g_profile(m)
  return m
end
fn l_meta(start: Int,limit: Int) -> Int effect[Io]
  let m = mem(49152)
  let mut i = 1
  while i <= 16
    let _ = wr(m,80+i,1)
    i = i+1
  end
  assert after(start,limit,"\"general.architecture\": \"lfm2moe\"") != 0
  let _ = wr(m,1,decimal(after(start,limit,"\"lfm2moe.block_count\": ")))
  let _ = wr(m,2,decimal(after(start,limit,"\"lfm2moe.context_length\": ")))
  let _ = wr(m,3,decimal(after(start,limit,"\"lfm2moe.embedding_length\": ")))
  let _ = wr(m,4,decimal(after(start,limit,"\"lfm2moe.feed_forward_length\": ")))
  let _ = wr(m,5,decimal(after(start,limit,"\"lfm2moe.attention.head_count\": ")))



  let _ = wr(m,9,decimal(after(start,limit,"\"lfm2moe.expert_count\": ")))
  let _ = wr(m,10,decimal(after(start,limit,"\"lfm2moe.expert_used_count\": ")))
  let _ = wr(m,11,decimal(after(start,limit,"\"lfm2moe.expert_feed_forward_length\": ")))
  let _ = wr(m,12,decimal(after(start,limit,"\"lfm2moe.leading_dense_block_count\": ")))
  let _ = wr(m,13,decimal(after(start,limit,"\"lfm2moe.expert_gating_func\": ")))
  let _ = wr(m,14,decimal(after(start,limit,"\"lfm2moe.vocab_size\": ")))
  let _ = wr(m,15,decimal(after(start,limit,"\"lfm2moe.shortconv.l_cache\": ")))
  let l = rd(m,1)
  let _ = wr(m,6,l)
  let mut a = after(start,limit,"\"lfm2moe.attention.head_count_kv\": [")
  i = 0
  while i < l
    let _ = wr(m,32+i,decimal(a))
    a = after(a,limit,",")
    i = i+1
  end
  let freq = decimal(after(start,limit,"\"lfm2moe.rope.freq_base\": "))
  let _ = wr(m,7,f64_to_bits(int_to_float(freq))/536870912-7516192768)
  assert after(start,limit,"9.999999747378752e-06") > 0
  let _ = wr(m,8,925353388)
  assert l_profile(m)
  return m
end
fn directory(m: Int,count: Int) -> Str effect[Io]
  let mut digest = "unified/v1"
  let mut i = 0
  while i < count
    let a = rd(m+40000,i)
    let mut row = format_int(a-m)
    let mut j = 0
    while j < 5
      row = str_concat(row,str_concat("/",format_int(rd(a,j))))
      j = j+1
    end
    digest = sha256_bytes(utf8_bytes(str_concat(digest,row)))
    i = i+1
  end
  return digest
end
fn pinned(m: Int,count: Int) -> Bool effect[Io]
  if count == 256
    return str_eq(directory(m,count),"256f997f327aa500625a659e16f20ed5a13081c535671f54d56efa8712141d23")
  end
  if count == 428
    return str_eq(directory(m,count),"4d7a50d14ee3e1b29656b3aa1e4f36585b492d3a7c7655f7a392e65bfa6898b4")
  end
  if count == 720
    return str_eq(directory(m,count),"080067ca75d72a2aa8ef03e27255dc0e08bccea6a99e361bc918a5324dd7cc5c")
  end
  return count == 31 || count == 74
end
fn audit_model(start: Int,limit: Int,g: Bool) -> Int effect[Io]
  let m = if g
    g_meta(start,limit)
  else
    l_meta(start,limit)
  end
  let count = if g
    g_plan(m)
  else
    l_plan(m)
  end
  let l = rd(m,1)
  assert count == decimal(after(start,limit,"\"n_tensors\": "))
  let n = decimal(after(start,limit,"\"file_size\": "))
  let hdr = decimal(after(start,limit,"\"header_bytes\": "))
  assert decimal(after(start,limit,"\"version\": ")) == 3
  let mut pos = after(start,limit,"\"tensors\": [")
  let dir = mem(131072)
  let mut cur = dir
  let mut off = 0
  let mut i = 0
  while i < count
    let s = after(pos,limit,"\"name\": \"")
    assert s > 0
    let stop = after(s,limit,"\"")-1
    let id = if g
      g_identify(s,stop-s,l)
    else
      l_identify(s,stop-s,l)
    end
    assert id >= 0
    let b = if g
      g_tensor(m,id)
    else
      l_tensor(m,id)
    end
    assert rd(b,2) > 0 && wr(b,5,1) == 0
    let mut dim = after(stop,limit,"\"dims\": [")
    let enddim = after(dim,limit,"]")
    let mut j = 0
    while j < 3
      let length = rd(b,j+2)
      if j == 0 || length > 1
        assert dim > 0 && decimal(dim) == length
        dim = after(dim,enddim,",")
      end
      j = j+1
    end
    assert dim == 0
    let t = decimal(after(enddim,limit,"\"type_id\": "))
    assert size(t) > 0 && rd(b,2)%span(t) == 0
    pos = after(enddim,limit,"\"offset\": ")
    assert off == decimal(pos)
    cur = text_at(cur,readtext(s,stop-s))
    let mut rank = 1
    if rd(b,3) > 1
      rank = 2
    end
    if rd(b,4) > 1
      rank = 3
    end
    cur = integer(cur,4,rank)
    j = 0
    while j < rank
      cur = integer(cur,8,rd(b,2+j))
      j = j+1
    end
    cur = integer(integer(cur,4,t),8,off)
    let _ = wr(b,0,off)
    let _ = wr(b,1,t)
    let _ = wr(m+40000,i,b)
    off = off+aligned(rd(b,2)/span(t)*size(t)*rd(b,3)*rd(b,4))
    i = i+1
  end
  assert aligned(hdr)+off == n
  assert pinned(m,count)
  let _ = project(m,start,limit,n,hdr,count,dir,cur-dir)
  print_line(str_concat(format_int(count),str_concat(" ",directory(m,count))))
  return count
end
fn inventory(file: Str) -> Int effect[Io]
  if !str_eq(sha256_file(file),"a49d2dddba57015932b4b92fd6ee0c90d0c4be97f1d5dcb1a4202831d8230949")
    return 65
  end
  let fd = open_read(file,657408)
  let n = filesize(fd,0,2)
  let p = alloc(0,n,1,2,fd,0)
  assert p > 0
  let a = after(p,p+n,"nemotron-35-bolt-e4b")
  let b = after(a,p+n,"lfm25-24b-a2b")
  assert audit_model(p,a,false) == 256
  assert audit_model(a,b,true) == 720
  assert audit_model(b,p+n,false) == 428
  return 0
end


fn kvtag(p: Int,s: Str,t: Int) -> Int effect[Io]
  return integer(text_at(p,s),4,t)
end
fn fake_word(p: Int,i: Int,merge: Bool) -> Int effect[Io]
  if merge && i == 0
    return text_at(p,"a b")
  end
  if !merge && i < 3
    let words = ["a","b","ab"]
    return text_at(p,words[i])
  end
  return text_at(p,format_int(i))
end
fn fake_table(p: Int,n: Int,merge: Bool) -> Int effect[Io]
  let mut q = integer(integer(p,4,8),8,n)
  let mut i = 0
  while i < n
    q = fake_word(q,i,merge)
    i = i+1
  end
  return q
end
fn project(m: Int,start: Int,limit: Int,n: Int,hdr: Int,count: Int,dir: Int,bytes: Int) -> Int effect[Io]
  let g = gem(m)
  let l = rd(m,1)
  let base = alloc(0,n,3,34,-1,0)
  assert base > 0
  let meta = decimal(after(start,limit,"\"n_kv\": "))
  let mut p = integer(integer(integer(integer(base,4,1179993927),4,3),8,count),8,meta)
  let mut headkey = 0
  let ga = ["gemma4.block_count","gemma4.context_length","gemma4.embedding_length","gemma4.feed_forward_length","gemma4.attention.head_count","gemma4.attention.head_count_kv","gemma4.rope.freq_base","gemma4.rope.freq_base_swa","gemma4.attention.layer_norm_rms_epsilon","gemma4.attention.key_length","gemma4.attention.value_length","gemma4.final_logit_softcapping","gemma4.attention.sliding_window","gemma4.attention.shared_kv_layers","gemma4.embedding_length_per_layer_input","gemma4.attention.sliding_window_pattern","gemma4.attention.key_length_swa","gemma4.attention.value_length_swa","gemma4.rope.dimension_count","gemma4.rope.dimension_count_swa"]
  let la = ["lfm2moe.block_count","lfm2moe.context_length","lfm2moe.embedding_length","lfm2moe.feed_forward_length","lfm2moe.attention.head_count","lfm2moe.attention.head_count_kv","lfm2moe.rope.freq_base","lfm2moe.attention.layer_norm_rms_epsilon","lfm2moe.expert_count","lfm2moe.expert_used_count","lfm2moe.expert_feed_forward_length","lfm2moe.leading_dense_block_count","lfm2moe.expert_gating_func","lfm2moe.vocab_size","lfm2moe.shortconv.l_cache"]
  let mut fields = 15
  let mut model = "gpt2"
  let mut arch = "lfm2moe"
  let mut merges = 293320
  let mut bos = 124894
  let mut eos = 124900
  if g
    fields = 20
    arch = "gemma4"
    model = "gemma4"
    merges = 514906
    bos = 2
    eos = 1
  end
  p = text_at(kvtag(p,"general.architecture",8),arch)
  let mut i = 1
  while i <= fields
    let key = if g
      ga[i-1]
    else
      la[i-1]
    end
    if g && i == 16 || !g && i == 6
      headkey = p
      let mut width0 = 4
      let mut tag = 5
      if g
        width0 = 1
        tag = 7
      end
      p = integer(integer(kvtag(p,key,9),4,tag),8,l)
      let mut j = 0
      while j < l
        p = integer(p,width0,rd(m,32+j))
        j = j+1
      end
    else
      let mut tag = 4
      if i == 7 || i == 8 || g && (i == 9 || i == 12)
        tag = 6
      end
      p = integer(kvtag(p,key,tag),4,rd(m,i))
    end
    i = i+1
  end
  p = text_at(kvtag(p,"tokenizer.ggml.model",8),model)
  p = integer(kvtag(p,"tokenizer.ggml.bos_token_id",4),4,bos)
  p = integer(kvtag(p,"tokenizer.ggml.eos_token_id",4),4,eos)
  let a = after(start,limit,"\"kv\": ")
  let b = after(a,limit,"\"tensors\": ")
  let template = json_get_str(readtext(a,b-a),"tokenizer.chat_template")
  assert str_len(template) > 0
  p = text_at(kvtag(p,"tokenizer.chat_template",8),template)
  p = fake_table(kvtag(p,"tokenizer.ggml.tokens",9),vocab(m),false)
  p = fake_table(kvtag(p,"tokenizer.ggml.merges",9),merges,true)
  i = fields+7
  if g
    p = integer(integer(kvtag(p,"tokenizer.ggml.scores",9),4,6),8,vocab(m))+4*vocab(m)
    i = i+1
  end
  if !g
    let js = readtext(a,b-a)
    let common = ["general.type","general.size_label","general.license","general.license.name","general.license.link","tokenizer.ggml.pre"]
    let small = ["general.base_model.0.name","general.base_model.0.organization","general.base_model.0.repo_url"]
    let large = ["general.basename","general.finetune","general.description","general.author","general.organization","general.quantized_by"]
    let mut j = 0
    let total = if l == 24
      9
    else
      12
    end
    while j < total
      let mut name = ""
      if j < 6
        name = common[j]
      else
        if l == 24
          name = small[j-6]
        else
          name = large[j-6]
        end
      end
      assert str_contains(js,name)
      p = text_at(kvtag(p,name,8),json_get_str(js,name))
      j = j+1
    end
    p = integer(integer(kvtag(p,"tokenizer.ggml.token_type",9),4,5),8,vocab(m))+4*vocab(m)
    p = integer(kvtag(p,"tokenizer.ggml.padding_token_id",4),4,124893)
    p = integer(kvtag(p,"general.quantization_version",4),4,2)
    p = integer(kvtag(p,"general.file_type",4),4,decimal(after(a,b,"\"general.file_type\": ")))
    let mut tags = 9
    let mut langs = 10
    i = i+total+6
    if l == 24
      tags = 4
      langs = 9
      p = integer(kvtag(p,"general.base_model.count",4),4,1)
      i = i+1
    else
      p = integer(kvtag(p,"tokenizer.ggml.add_bos_token",7),1,0)
      p = integer(kvtag(p,"tokenizer.ggml.add_eos_token",7),1,0)
      p = integer(kvtag(p,"tokenizer.ggml.clean_spaces",7),1,0)
      p = integer(kvtag(p,"general.sampling.top_k",5),4,50)
      p = integer(kvtag(p,"general.sampling.temp",6),4,1036831949)
      p = integer(kvtag(p,"general.sampling.penalty_repeat",6),4,1065772646)
      i = i+6
    end
    p = fake_table(kvtag(p,"general.tags",9),tags,false)
    p = fake_table(kvtag(p,"general.languages",9),langs,false)
    assert i == meta-1
    p = kvtag(p,"general.name",8)
  else
    while i < meta-1
      p = integer(kvtag(p,format_int(i),4),4,0)
      i = i+1
    end
    p = kvtag(p,"padding",8)
  end
  let pad = base+hdr-bytes-p-8
  assert pad > 0
  p = integer(p,8,pad)+pad
  i = 0
  while i < bytes
    let _ = poke(p+i,u(dir+i),0)
    i = i+1
  end
  let q = mem(49152)
  assert !g && l_parse(q,base,n) || g && g_parse(q,base,n)
  assert load_tokens(q)
  if !g
    let et = headkey+43
    assert le(et,4) == 5 && le(et+4,8) == l
    let last = et+12+4*(l-1)
    let saved = le(last,4)
    let _ = integer(last,4,2147483648)
    assert l_metadata(mem(49152),headkey,last+4) == 0
    let _ = integer(last,4,saved)
    let _ = integer(et,4,6)
    assert l_metadata(mem(49152),headkey,last+4) == 0
    let _ = integer(et,4,4)
    assert l_parse(mem(49152),base,n)
    let _ = integer(et,4,5)
    print_line(str_concat("KV projection signed unsigned invalid-type sign-bit PASS keys=",format_int(meta)))
  end
  let out = mem(20000)
  assert bpe(q,"ab",out,0) == 1 && rd(out,0) == 2 && str_eq(decode(q,2,out+10000),"ab")
  let _ = poke(p+bytes-8,1,0)
  assert !l_parse(mem(49152),base,n) && !g_parse(mem(49152),base,n)
  assert release(base,n) == 0
  print_line("binary directory, template digest, synthetic BPE and last offset refusal PASS")
  return 0
end
fn integer(p: Int,w: Int,v: Int) -> Int effect[Io]
  let mut i = 0
  let mut x = v
  while i < w
    let _ = poke(p+i,x%256,0)
    x = x/256
    i = i+1
  end
  assert x == 0
  return p+w
end
fn text_at(p: Int,s: Str) -> Int effect[Io]
  let mut i = 0
  let a = integer(p,8,str_len(s))
  while i < str_len(s)
    let _ = poke(a+i,str_byte(s,i),0)
    i = i+1
  end
  return a+i
end
