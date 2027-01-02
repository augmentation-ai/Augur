fn audit(base: Int,n: Int) -> Int effect[Io]
  let small = n == 128*(4+34+2+144+210)
  if !small && n != 128*(4+34+84+144+210)
    return 65
  end
  let x = mem(8192)
  let v = x+2048
  let types = [0,8,10,12,14]
  let mut i = 0
  while i < 256
    let _ = setf(x,i,int_to_float(i%11-5)/8.0)
    i = i+1
  end
  let mut p = base
  i = 0
  while i < 5
    let mut t = types[i]
    if i == 2 && small
      t = 30
    end
    let mut b = 0
    while b < 128
      let one = x+4096
      let mut width0 = span(t)
      let mut start = p
      let mut k = 0
      if width0 == 1
        width0 = 8
        k = b%8
        start = p-k*size(t)
      end
      let mut j = 0
      while j < span(t)
        let _ = setf(one,k+j,1.0)
        assert pool_mul(start,one,v+j*8,width0,1,t,1) == 0
        let _ = setf(one,k+j,0.0)
        j = j+1
      end
      if j == 1
        let _ = setf(one,k,val(x,0))
        assert pool_mul(start,one,v+8,8,1,t,1) == 0
        let _ = setf(one,k,0.0)
      else
        assert pool_mul(p,x,v+j*8,j,1,t,1) == 0
      end
      assert emit(1,v,8*(j+1)) == 8*(j+1)
      p = p+size(t)
      b = b+1
    end
    i = i+1
  end
  return 0
end
extern fn poke(p: Int,v: Int,o: Int) -> Int effect[Io] safety[Safe] c_symbol "__atomic_exchange_1"
fn bench(n: Int) -> Int effect[Io]
  if n != 2048 && n != 2560
    return 65
  end
  let stride = n/256*144
  let w = mem(stride*n)
  let x = mem(n*24)
  let y = x+n*8
  let z = y+n*8
  let mut i = 0
  while i < stride*n
    let mut b = (i*191+i/151+33)%256
    if i%144 < 4
      b = 16
    end
    let _ = poke(w+i,b,0)
    i = i+1
  end
  i = 0
  while i < n
    let _ = setf(x,i,int_to_float(i%29-14)/27.0)
    i = i+1
  end
  let count = pool_count()
  assert pool_mul(w,x,z,n,n,12,0) == 0
  let mut j = 0
  while j < 3
    let begin = clock_monotonic_ns()
    i = 0
    while i < n
      let _ = setf(y,i,dotrow(w+i*stride,12,n,x))
      i = i+1
    end
    let mid = clock_monotonic_ns()
    assert pool_mul(w,x,z,n,n,12,1) == 0
    let single = clock_monotonic_ns()
    assert pool_mul(w,x,z,n,n,12,0) == 0
    let finish = clock_monotonic_ns()
    i = 0
    while i < n
      let d = val(y,i)-val(z,i)
      assert d >= -0.00001 && d <= 0.00001
      i = i+1
    end
    assert count == pool_count() && finish-single < mid-begin
    print_line(str_concat("h=",format_int(n)))
    print_line(str_concat("scalar_ns=",format_int(mid-begin)))
    print_line(str_concat("simd_ns=",format_int(single-mid)))
    print_line(str_concat("pool_ns=",format_int(finish-single)))
    print_line(str_concat("speedup_floor=",format_int((mid-begin)/(finish-single))))
    print_line(str_concat("reused_workers=",format_int(count)))
    j = j+1
  end
  return 0
end
