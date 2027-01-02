module pin
fn pinned(file: Str,expected: Str) -> Bool effect[Io]
  let r = proc_run_argv(cli_arg(1),str_concat("hash\n",file),".",10000)
  return json_get_int(r,"rc",-1) == 0 && !json_get_bool(r,"timed_out",true) && str_eq(json_get_str(r,"stdout"),str_concat(expected,"\n"))
end
fn main() -> Int effect[Io]
  if !pinned("extract.aug","9a7f6eb166aae46fb757f09cb634007d001faef6e32ea5388ec24a1997564a8a") || !pinned("train.aug","ef899396320935c3d0350c7e977c399ec127a00214c1e1d1b4af92c886e4b131") || !pinned("driver.aug","5aba17d54c99e8d405a267079046f5eaec6814f8c4706d2e07e5d003a11fa02c") || !str_eq(sha256_file("simd.c"),"5ecaf6bce22aadf46f6e9a92e3933d78b1eb397e6581c5a66594c756e57e56c8")
    return exit_code(65)
  end
  print_line("AST and helper PASS")
  return exit_code(0)
end
