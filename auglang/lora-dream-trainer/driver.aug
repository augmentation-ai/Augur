module native_cc
fn main() -> Int effect[Io]
  let mut args = "-march=native\n-Wl,--wrap=bcopy\n-Wno-int-conversion\n-ffp-contract=off"
  let mut i = 1
  while i < cli_argc()
    let path = cli_arg(i)
    if str_len(path)>6 && str_eq(str_slice(path,str_len(path)-6,str_len(path)),".aug.c")
      if !str_eq(str_slice(path,0,str_len(env_get("TMPDIR"))+1),str_concat(env_get("TMPDIR"),"/")) || str_contains(path,"..")
        return exit_code(2)
      end
      let r = proc_run_argv("/usr/bin/sed",str_concat("-i\n-e\n/^extern .* __atomic_/d\n-e\n/^extern .* __builtin_/d\n",path),env_get("TMPDIR"),10000)
      if json_get_int(r,"rc",99) != 0
        return exit_code(3)
      end
    end
    args = str_concat(args,str_concat("\n",cli_arg(i)))
    i = i + 1
  end
  let r = proc_run_argv("/usr/bin/gcc",args,env_get("TMPDIR"),120000)
  if json_get_int(r,"rc",99) != 0
    eprint_line(json_get_str(r,"stderr"))
    return exit_code(1)
  end
  return exit_code(0)
end

