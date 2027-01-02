module campaign

fn run(exe: Str,args: Str) -> Int effect[Io]
  let r = proc_run_argv(exe,args,".",20000)
  assert !json_get_bool(r,"timed_out",true)
  if !str_eq(json_get_str(r,"stderr"),"")
    print_line(json_get_str(r,"stderr"))
    return exit_code(72)
  end
  return json_get_int(r,"rc",-999)
end
fn trial(file: Str,old: Str,newtext: Str,want: Int) -> Int effect[Io]
  let original = str_from_bytes(fs_read_bytes(str_concat("clean/",file)))
  let mut i = 0
  let mut hit = -1
  while i+str_len(old) <= str_len(original)
    if str_byte(original,i) == str_byte(old,0) && str_eq(str_slice(original,i,i+str_len(old)),old)
      assert hit < 0
      hit = i
    end
    i = i+1
  end
  assert hit >= 0
  let changed = str_concat(str_slice(original,0,hit),str_concat(newtext,str_slice(original,hit+str_len(old),str_len(original))))
  assert !str_eq(changed,original)
  assert fs_write_atomic(file,utf8_bytes(changed))
  let status = compile()
  assert fs_write_atomic(file,utf8_bytes(original))
  assert status == 0
  let code = run("./mutant","")
  print_line(str_concat(old,str_concat(" -> ",str_concat(newtext,str_concat(" rc=",format_int(code))))))
  assert code == want
  return 1
end
fn compile() -> Int effect[Io]
  let dir = env_get("TMPDIR")
  let args = str_concat("build\n",str_concat(dir,str_concat("/checks.aug\n--fn\nmain\n--opt\n0\n--cc\n",str_concat(dir,str_concat("/driver\n-o\n",str_concat(dir,"/mutant"))))))
  return run(cli_arg(1),str_concat(args,str_concat("\n--extra-c\n",str_concat(dir,"/simd.c"))))
end
fn main() -> Int effect[Io]
  let j = "checks.aug"
  assert compile()==0 && run("./mutant","")==0
  let mut n = trial(j,"before>after","before>=after",41)
  n = n+trial(j,"after>=0","after>= -1",41)
  n = n+trial(j,"newcount>old","newcount>=old",41)
  n = n+trial(j,"newcount==goal","newcount>=goal-1",41)
  n = n+trial(j,"held==6","held>=5",41)
  n = n+trial(j,"retained>=held","retained+1>=held",41)
  n = n+trial(j,"retained<=6","retained<=7",41)
  n = n+trial(j,"return 27317","return 27318",41)
  n = n+trial(j,"return 15387","return 15388",41)
  n = n+trial(j,"return 324","return 323",41)
  n = n+trial(j,"return 12366","return 12365",41)
  n = n+trial(j,"return 471","return 472",41)
  n = n+trial(j,"scale = scale*0.5","scale = scale*0.6",41)
  n = n+trial(j,"s+2.0*u","s+1.0*u",41)
  n = n+trial(j,"sign = 2147483648","sign = 0",41)
  n = n+trial(j,"return 0.0-v\n  end\n  return v\nend\nfn dot","return v\n  end\n  return v\nend\nfn dot",41)
  n = n+trial(j,"dot(w+r*20480,h)","dot(w,h)",41)
  n = n+trial(j,"axpy(y,w+327680+r*20480,v)","axpy(y,w+327680+r*20480,0.0-v)",41)
  n = n+trial(j,"save(y,j,val(h,j))","save(y,j,0.0)",41)
  n = n+trial(j,"val(dst,i)+f*val(x,i)","val(dst,i)-f*val(x,i)",41)
  n = n+trial(j,"get(post+16,0)==get(pre+16,0)","get(post+16,0)<=get(pre+16,0)",41)
  n = n+trial(j,"get(pre+16,0)==3*(ep-1)","get(pre+16,0)==3*ep",41)
  n = n+trial(j,"return j+6","return j+5",41)
  n = n+trial(j,"if ep%2==0","if ep%2==1",41)
  assert n==24
  print_line("24 killed, 0 survivors, 0 compile errors")
  return exit_code(0)
end
