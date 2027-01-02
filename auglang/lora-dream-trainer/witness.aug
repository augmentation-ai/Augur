fn main() -> Int effect[Io]
  if !gate(2,1,0,3,6,6,3) || gate(2,2,0,3,6,6,3) || gate(2,-1,0,3,6,6,3) || gate(2,1,0,2,6,6,3) || gate(2,1,3,3,6,6,3) || gate(2,1,0,3,5,6,3) || gate(2,1,0,3,6,5,3) || gate(2,1,0,3,6,7,3)
    return exit_code(41)
  end
  if label(0)!=27317 || label(1)!=15387 || label(2)!=324 || label(3)!=12366 || label(4)!=220 || label(5)!=19 || label(6)!=720 || label(7)!=220 || label(8)!=471
    return exit_code(41)
  end
  let e = expneg(-2.0)
  let l = lnpos(5.0)
  if e<0.13533528323660 || e>0.13533528323663 || l<1.60943791243409 || l>1.60943791243411
    return exit_code(41)
  end
  if f32(1.0)!=1065353216 || f32(-1.0)!=3212836864 || unpack(3212836864)!= -1.0 || unpack(0)!=0.0
    return exit_code(41)
  end
  let w = mem(655360)
  let h = mem(20480)
  let y = mem(20480)
  let z = mem(128)
  let _ = save(h,2559,3.0)
  let _ = save(w,40959,2.0)
  let _ = save(w,81919,-4.0)
  let _ = adapt(w,h,y,z)
  if val(y,2559)!= -21.0 || val(z,15)!=6.0 || val(y,0)!=0.0
    return exit_code(41)
  end
  let pre = mem(32)
  let post = mem(32)
  let _ = put(pre,2,0)
  let _ = put(pre+16,6,0)
  let _ = put(post+16,6,0)
  let _ = put(post+8,3,0)
  let _ = put(pre+24,6,0)
  let _ = put(post+24,6,0)
  if !admission(pre,post,3) || indexof(3)!=9 || indexof(8)!=14 || !eq(slotname(3),"B")
    return exit_code(41)
  end
  let _ = put(post+16,5,0)
  if admission(pre,post,3)
    return exit_code(41)
  end
  return exit_code(0)
end
