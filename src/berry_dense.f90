! All-pairs Gamma-point Berry localization for pbc_loc, without DIIS.
! Input moments include the lattice length factors used by serial22berry.
! Return the real orthogonal transformation, so C only needs updating once.
subroutine berry_dense(nmo, mo_zdip, maxcyc, conv_tol, u, converged)
 use lo_info, only: QPI, HPI, upd_thres
 implicit none
 integer, intent(in) :: nmo, maxcyc
!f2py intent(in) :: nmo, maxcyc
 complex(kind=8), intent(in) :: mo_zdip(3,nmo,nmo)
!f2py depend(nmo) :: mo_zdip
 real(kind=8), intent(in) :: conv_tol
 real(kind=8), intent(out) :: u(nmo,nmo)
!f2py depend(nmo) :: u
 logical, intent(out) :: converged
 integer :: i, j, it, nrot, width, last_change(nmo)
 logical :: use_threads
 real(kind=8) :: gain
 real(kind=8), allocatable :: z(:,:,:)

 ! Transpose the same upper triangle used by serial22berry. Each pair
 ! stores Re(x), Im(x), Re(y), Im(y), Re(z), Im(z) contiguously.
 allocate(z(6,nmo,nmo))
 u = 0d0
 do i = 1, nmo
  u(i,i) = 1d0
  do j = i, nmo
   z(1:6:2,j,i) = real(mo_zdip(:,i,j),kind=8)
   z(2:6:2,j,i) = aimag(mo_zdip(:,i,j))
  end do
 end do

 converged = .false.
 last_change = 0
 use_threads = nmo >= 128
 width = 64
 do it = 1, maxcyc
  call sweep(width, gain, nrot)
  write(6,'(A,I0,A,ES16.8,A,I0,A,I0)') 'niter=', it, ', sum_change=', &
   gain, ' rotations=', nrot, ' panel=', width
  if(gain < conv_tol) then
   converged = .true.
   call prt_loc_conv_remark(it, maxcyc, 'berry_dense')
   exit
  end if
  ! Sparse late sweeps need fewer barriers. Process a whole row at once.
  width = merge(nmo, 64, nrot < 12*nmo)
  use_threads = nmo >= 128 .and. nrot >= nmo/8
 end do

contains

 subroutine sweep(block_size, change, rotations)
!$ use omp_lib, only: omp_get_thread_num, omp_get_num_threads
  implicit none
  integer, intent(in) :: block_size
  real(kind=8), intent(out) :: change
  integer, intent(out) :: rotations
  integer, parameter :: batch = 16, stripe = 24
  integer :: row, col, k, first, last, p, start, count, tid, nt, lo, hi
  integer :: beginrow, endrow, slot, offset, nactive(batch), active(nmo,batch), done(nmo)
  real(kind=8) :: cosines(nmo,batch), sines(nmo,batch)
  real(kind=8) :: a, b, h, angle, c, s, x, f(6), g(6), r(6), d(6)

  change = 0d0
  rotations = 0
!$omp parallel if(use_threads) private(beginrow,endrow,slot,offset,row,col,k,first,last,p,start) &
!$omp& private(tid,nt,lo,hi,a,b,h,angle,c,s,x,f,g,r,d)
  tid = 0
  nt = 1
!$ tid = omp_get_thread_num()
!$ nt = omp_get_num_threads()
  do beginrow = 1, nmo-1, batch
   endrow = min(beginrow+batch-1,nmo-1)
   do row = beginrow, endrow
    slot = row-beginrow+1
    offset = 0
    do first = row+1, nmo, block_size
     last = min(first+block_size-1, nmo)
     ! Only this panel affects its next pivot. Compute angles in exactly
     ! the same (row,col) order as the serial Jacobi routine.
!$omp master
     count = offset
     do col = first, last
      done(col) = count
      ! If neither endpoint moved in the previous or current sweep, this
      ! pivot already failed the same threshold with identical inputs.
      if(max(last_change(row),last_change(col)) < it-1) cycle
      f = z(:,row,row)
      g = z(:,col,col)
      r = z(:,col,row)
      d = f - g
      a = dot_product(r,r) - 0.25d0*dot_product(d,d)
      b = dot_product(d,r)
      h = hypot(a,b)
      if(h + a < upd_thres) cycle
      change = change + (h + a)
      angle = 0.25d0*asin(max(-1d0,min(1d0,b/h)))
      if(a > 0d0) angle = QPI - angle
      if(a < 0d0 .and. b < 0d0) angle = HPI + angle
      if(angle > QPI) angle = angle - HPI
      c = cos(angle)
      s = sin(angle)
      last_change(row) = it
      last_change(col) = it
      count = count + 1
      done(col) = count
      active(count,slot) = col
      cosines(count,slot) = c
      sines(count,slot) = s
      z(:,row,row) = (c*c)*f + (s*s)*g + (2*(s*c))*r
      z(:,col,col) = (s*s)*f + (c*c)*g - (2*(s*c))*r
      z(:,col,row) = (2*(c*c)-1)*r - (s*c)*d
      do k = col+1, last
       r = z(:,k,row)
       z(:,k,row) = c*r + s*z(:,k,col)
       z(:,k,col) = c*z(:,k,col) - s*r
      end do
     end do
     rotations = rotations + (count-offset)
     nactive(slot) = count
!$omp end master
!$omp barrier
     if(count > offset) then
      ! Update only the still-live triangle. Within this panel, each
      ! column has already seen the rotations through its own pivot.
!$omp do schedule(static,8)
      do k = row+1, last-1
       start = offset+1
       if(k >= first) start = done(k) + 1
       if(start > count) cycle
       r = z(:,k,row)
       do p = start, count
        col = active(p,slot)
        c = cosines(p,slot)
        s = sines(p,slot)
        g = z(:,col,k)
        z(:,col,k) = c*g - s*r
        r = c*r + s*g
       end do
       z(:,k,row) = r
      end do
!$omp end do nowait
      ! The trailing part is disjoint from the preceding loop.
      lo = last + (nmo-last)*tid/nt + 1
      hi = last + (nmo-last)*(tid+1)/nt
      do p = offset+1, count
       col = active(p,slot)
       c = cosines(p,slot)
       s = sines(p,slot)
       do k = lo, hi
        r = z(:,k,row)
        z(:,k,row) = c*r + s*z(:,k,col)
        z(:,k,col) = c*z(:,k,col) - s*r
       end do
      end do
     end if
     offset = count
!$omp barrier
    end do
   end do

   ! Earlier columns are frozen for all later pivot rows. Keep a column
   ! hot while replaying a batch of rotations in the original order.
!$omp do schedule(static,8)
   do k = 1, endrow-1
    do row = max(beginrow,k+1), endrow
     slot = row-beginrow+1
     if(nactive(slot) == 0) cycle
     r = z(:,row,k)
     do p = 1, nactive(slot)
      col = active(p,slot)
      c = cosines(p,slot)
      s = sines(p,slot)
      g = z(:,col,k)
      z(:,col,k) = c*g - s*r
      r = c*r + s*g
     end do
     z(:,row,k) = r
    end do
   end do
!$omp end do nowait
   ! U does not enter the objective. Block its rows for the same reuse.
!$omp do schedule(static)
   do lo = 1, nmo, stripe
    hi = min(lo+stripe-1,nmo)
    do row = beginrow, endrow
     slot = row-beginrow+1
     do p = 1, nactive(slot)
      col = active(p,slot)
      c = cosines(p,slot)
      s = sines(p,slot)
!$omp simd private(x)
      do k = lo, hi
       x = u(k,row)
       u(k,row) = c*x + s*u(k,col)
       u(k,col) = c*u(k,col) - s*x
      end do
     end do
    end do
   end do
!$omp end do
  end do
!$omp end parallel
 end subroutine sweep
end subroutine berry_dense
